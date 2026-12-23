#!/usr/bin/env python3
"""
dyhpo_sampler.py  —  DyHPO wrapper for the amplitude HPO sweep.

Wraps DyHPOAlgorithmND with:
  - Continuous HP search space → discrete pre-sampled candidate grid
  - 1D fidelity axis: t_steps only (full dataset is always used)
  - Persistent state (pickle) on AFS between HTCondor jobs

Typical usage in run_trial.py:

    with DyHPOSampler.locked(state_path, output_path) as sampler:
        hp_idx, hp_params, t_steps = sampler.suggest()

    # ... run training ...

    with DyHPOSampler.locked(state_path, output_path) as sampler:
        sampler.observe(hp_idx, t_steps, val_loss)
"""

import fcntl
import sys as _sys
import itertools
import math
import os
import pickle
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from dirlock import dir_lock
except ImportError:     # imported from sweep/ without the repo root on sys.path
    _sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from dirlock import dir_lock


# ---------------------------------------------------------------------------
# Candidate sampling
# ---------------------------------------------------------------------------

def _sample_candidates(hp_space: List[dict], n: int, seed: int) -> List[dict]:
    """
    Draw n quasi-random (Sobol if scipy available, else uniform random)
    configurations from the HP search space.

    hp_space entry formats (same as sweep_config.yaml search_space):
        {'name': '...', 'type': 'float_log',   'low': ..., 'high': ...}
        {'name': '...', 'type': 'float_uniform','low': ..., 'high': ...}
        {'name': '...', 'type': 'int_uniform',  'low': ..., 'high': ...}
        {'name': '...', 'type': 'int_log',      'low': ..., 'high': ...}
        {'name': '...', 'type': 'categorical',  'choices': [...]}
    """
    rng = np.random.default_rng(seed)

    # Build a [0,1] sobol sample if scipy is available, else uniform
    n_cont = sum(1 for e in hp_space if e['type'] != 'categorical')
    try:
        from scipy.stats.qmc import Sobol
        sampler = Sobol(d=n_cont, scramble=True, seed=seed)
        unit_cube = sampler.random(n)       # shape (n, n_cont)
    except Exception:
        unit_cube = rng.random((n, n_cont))

    candidates = []
    for row in range(n):
        cfg = {}
        cont_idx = 0
        for entry in hp_space:
            name = entry['name']
            t    = entry['type']
            if t == 'float_log':
                lo, hi = math.log(entry['low']), math.log(entry['high'])
                cfg[name] = math.exp(lo + unit_cube[row, cont_idx] * (hi - lo))
                cont_idx += 1
            elif t == 'float_uniform':
                cfg[name] = entry['low'] + unit_cube[row, cont_idx] * (entry['high'] - entry['low'])
                cont_idx += 1
            elif t == 'int_uniform':
                cfg[name] = int(round(
                    entry['low'] + unit_cube[row, cont_idx] * (entry['high'] - entry['low'])
                ))
                cont_idx += 1
            elif t == 'int_log':
                lo, hi = math.log(entry['low']), math.log(entry['high'])
                cfg[name] = int(round(math.exp(lo + unit_cube[row, cont_idx] * (hi - lo))))
                cont_idx += 1
            elif t == 'categorical':
                choices = entry['choices']
                cfg[name] = choices[rng.integers(len(choices))]
            else:
                raise ValueError(f"Unknown search space type: {t!r}")
        candidates.append(cfg)
    return candidates


def _encode_candidates(hp_space: List[dict], candidates_raw: List[dict]):
    """
    Convert list-of-dicts to numpy array for DyHPO.

    Categorical HPs are label-encoded as integers (0, 1, 2, ...) using the
    order of ``choices`` in hp_space so the mapping is deterministic.

    Returns
    -------
    array : np.ndarray, shape (n, n_params)
    log_indicator : list[bool]  — True for params sampled in log scale
    """
    param_order   = [e['name'] for e in hp_space]
    log_indicator = [e['type'] in ('float_log', 'int_log') for e in hp_space]

    cat_encoders = {
        e['name']: {v: i for i, v in enumerate(e['choices'])}
        for e in hp_space if e['type'] == 'categorical'
    }

    rows = []
    for cfg in candidates_raw:
        row = []
        for name in param_order:
            val = cfg[name]
            if name in cat_encoders:
                val = cat_encoders[name][val]
            row.append(val)
        rows.append(row)
    return np.array(rows, dtype=float), log_indicator


# ---------------------------------------------------------------------------
# DyHPOSampler
# ---------------------------------------------------------------------------

MIN_GAP = 0.05   # a twentieth of each searched range: a wave's guided trials at least this far apart (_suggest_gp)


class DyHPOSampler:
    """
    Manages a pool of pre-sampled HP candidates and drives DyHPOAlgorithmND.

    Parameters
    ----------
    hp_space : list[dict]
        search_space from sweep_config.yaml
    fidelity_grid : dict
        ``{'t_steps': [lvl1, ...]}``
    n_candidates : int
        Number of HP configurations to pre-sample (fixed for the sweep lifetime)
    seed : int
    output_path : str
        Directory for DyHPO surrogate checkpoints (on EOS)
    n_startup : int
        Number of random evaluations before the surrogate kicks in
    total_budget : int
        Max total evaluations before DyHPO raises
    surrogate : str
        'dyhpo' (deep-kernel GP over the fidelity ladder, the default) or 'gp': after the same start-up trials,
        a plain GP (Matern-5/2 ARD + white noise, sklearn) with expected improvement over the same candidate
        pool, as in the likelihoods project's sweep/dyhpo_sampler.py. Single fidelity only.
    objective_scale : str
        How an observed objective becomes the surrogate's label, for both surrogates: 'log' (-log10, for a loss
        spanning decades; needs every value > 0), 'linear' (the raw value, standardised: an objective that can be
        <= 0, e.g. a heteroscedastic NLL), or 'auto' (the default: 'linear' as soon as any observed value is
        <= 0, else 'log', which is what every positive-loss sweep always used).
    """

    def __init__(
        self,
        hp_space: List[dict],
        fidelity_grid: dict,
        n_candidates: int = 300,
        seed: int = 42,
        output_path: str = '.',
        n_startup: int = 10,
        total_budget: int = 10_000,
        surrogate: str = 'dyhpo',
        objective_scale: str = 'auto',
    ):
        if surrogate not in ('dyhpo', 'gp'):
            raise ValueError(f"surrogate must be 'dyhpo' or 'gp', not {surrogate!r}")
        if surrogate == 'gp' and len(fidelity_grid['t_steps']) != 1:
            raise ValueError("surrogate 'gp' supports a single fidelity level only")
        if objective_scale not in ('auto', 'log', 'linear'):
            raise ValueError(f"objective_scale must be 'auto', 'log' or 'linear', not {objective_scale!r}")
        self.surrogate     = surrogate
        self.objective_scale = objective_scale
        self.hp_space      = hp_space
        self.fidelity_grid = fidelity_grid
        self.n_candidates  = n_candidates
        self.seed          = seed

        # Pre-sample and encode candidates
        self.candidates_raw = _sample_candidates(hp_space, n_candidates, seed)
        self.candidates_array, self.log_indicator = _encode_candidates(hp_space, self.candidates_raw)

        budget_dim = 1

        surrogate_config = {
            'nr_layers':           2,
            'nr_initial_features': self.candidates_array.shape[1],
            'layer1_units':        64,
            'layer2_units':        128,
            'obs_embed_dim':       16,
            'batch_size':          64,
            'nr_epochs':           1000,
            'nr_patience_epochs':  10,
            'learning_rate':       0.001,
            'budget_dim':          budget_dim,
        }

        from sweep.dyhpo.hpo_method import DyHPOAlgorithmND
        self.algorithm = DyHPOAlgorithmND(
            fidelity_grid=fidelity_grid,
            hp_candidates=_preprocess_candidates(self.candidates_array, self.log_indicator),
            log_indicator=self.log_indicator,
            seed=seed,
            total_budget=total_budget,
            output_path=output_path,
            dataset_name='amplitude_sweep',
            surrogate_config=surrogate_config,
            n_startup=n_startup,
            objective_scale=objective_scale,
        )

        # Raw (not negated) val_loss history: {hp_idx: {combo: val_loss}}
        self._val_loss_history: Dict[int, Dict[tuple, float]] = {}
        # Per-dataset val_losses at the best checkpoint: {hp_idx: {combo: {ds_name: loss}}}
        self._proc_val_loss_history: Dict[int, Dict[tuple, dict]] = {}
        # Insertion-order list of (hp_idx, combo) for chronological history plot
        self._eval_order: List[tuple] = []
        # Number of times each HP's range has been extended: {param_name: int}
        self._extension_count: Dict[str, int] = {}
        # hp indices suggested but not yet observed (in-flight jobs)
        self._in_flight: set = set()

    # ------------------------------------------------------------------
    # Combo encode / decode helpers
    # ------------------------------------------------------------------

    def _to_combo(self, t_steps: int) -> tuple:
        """Convert t_steps to internal combo tuple."""
        return (self.fidelity_grid['t_steps'].index(t_steps),)

    def _from_combo(self, combo: tuple) -> int:
        """Convert internal combo tuple to t_steps."""
        return self.fidelity_grid['t_steps'][combo[0]]

    def best_predicted_per_combo(self) -> dict:
        """
        Use the surrogate to find the best predicted HP config for each fidelity combo.

        Returns {internal_combo: hp_idx} — the hp_idx with the highest predicted mean
        (lowest predicted val_loss) among all unevaluated (hp_idx, combo) pairs.
        Combos where every hp_idx has already been observed are absent from the result.
        Returns an empty dict if no surrogate model has been trained yet.
        """
        if self.algorithm.model is None:
            return {}

        means, _stds, hp_indices, combos = self.algorithm._predict()

        best = {}  # combo -> (hp_idx, mean)
        for mean, hp_idx, combo in zip(means, hp_indices, combos):
            if combo not in best or mean > best[combo][1]:
                best[combo] = (hp_idx, float(mean))

        return {combo: hp_idx for combo, (hp_idx, _) in best.items()}

    # ------------------------------------------------------------------
    # Main interface
    # ------------------------------------------------------------------

    def suggest(self, max_t_steps: int = None, zone: tuple = None) -> Tuple[int, dict, int]:
        """
        Returns
        -------
        hp_idx    : int  — index into candidates_raw/candidates_array
        hp_params : dict — {param_name: value}
        t_steps   : int  — training steps for this evaluation

        max_t_steps : if set, clamp the suggested t_steps to the highest
            fidelity level that does not exceed this value.
        zone : (HP name, low, high): the guided trial is chosen among the candidates in that part of the range, by the
            surrogate trained on every observation. An extended range's new part, where expected improvement may never go
        """
        assert zone is None or self.surrogate == 'gp', "a zone is the GP surrogate's"
        if self.surrogate == 'gp':
            hp_idx, combo = self._suggest_gp(zone), self.algorithm.all_combos[0]
        else:
            hp_idx, combo = self.algorithm.suggest(exclude=self._in_flight)
        self._in_flight.add(hp_idx)
        t_steps = self._from_combo(combo)
        if max_t_steps is not None and t_steps > max_t_steps:
            allowed = [t for t in self.fidelity_grid['t_steps'] if t <= max_t_steps]
            t_steps = max(allowed) if allowed else self.fidelity_grid['t_steps'][0]
        return hp_idx, self.candidates_raw[hp_idx], t_steps

    def _suggest_gp(self, zone: tuple = None) -> int:
        """Start-up trials in DyHPO's order, then a plain GP + expected improvement over the candidate pool
        (the likelihoods project's `_suggest_gp`). Labels go through the same objective transform as the DyHPO path
        (`DyHPOAlgorithmND._obj`: -log10 for a positive loss, the raw value for a signed one), then are
        standardised; a diverged trial without an observation counts as the worst value seen."""
        alg = self.algorithm
        if len(alg._real_obs()) >= len(alg.init_conf_indices):   # folded observations cover the random start
            alg.initial_random_index = len(alg.init_conf_indices)
        while alg.initial_random_index < len(alg.init_conf_indices):
            h = int(alg.init_conf_indices[alg.initial_random_index])
            alg.initial_random_index += 1
            if h not in self._in_flight and h not in alg.diverged_configs:
                return h
        X = alg.hp_candidates
        hs = [h for h in self._val_loss_history if self._val_loss_history[h]]
        cand = [i for i in range(len(X)) if i not in self._val_loss_history
                and i not in alg.diverged_configs and i not in self._in_flight]
        if not cand:                                   # everything observed or in flight: lift the exclusions
            cand = [i for i in range(len(X)) if i not in alg.diverged_configs] or list(range(len(X)))
        if zone:
            name, lo, hi = zone
            cand = [i for i in cand if lo <= self.candidates_raw[i][name] <= hi]
            assert cand, f"no untried candidate with {name} in [{lo}, {hi}]: extend the range first (sweep/extend_sweep.py)"
        if not hs:                                     # nothing observed yet (every start-up trial failed)
            return int(np.random.default_rng(self.seed + len(alg.diverged_configs)).choice(cand))
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
        from scipy.stats import norm
        y = np.array([alg._obj(-min(self._val_loss_history[h].values())) for h in hs], dtype=float)
        mu, sd = y.mean(), y.std() or 1.0
        ys = list((y - mu) / sd); Xs = [X[h] for h in hs]
        for h in sorted(alg.diverged_configs):         # a diverged trial counts as the worst result
            if h not in self._val_loss_history:
                Xs.append(X[h]); ys.append(min(ys[:len(hs)]))
        # a wave's guided trials are suggested blind of each other and all landed on the same EI peak
        # (zng1_lloca_lr_search wave 2, 2026-12-04: three trials at lr 6.67e-4, one point bought for three runs): a
        # candidate closer than MIN_GAP (unit-cube distance) to a trial in flight is not offered
        busy = [X[h] for h in self._in_flight if h not in self._val_loss_history]
        if busy:
            far = [i for i in cand if min(np.linalg.norm(X[i] - b) for b in busy) >= MIN_GAP]
            cand = far or cand
        gp = GaussianProcessRegressor(
            ConstantKernel(1.0) * Matern(length_scale=np.ones(X.shape[1]), nu=2.5, length_scale_bounds=(1e-2, 1e2))
            + WhiteKernel(0.1, (1e-4, 1)), n_restarts_optimizer=5, random_state=0).fit(np.array(Xs), np.array(ys))
        m, s = gp.predict(X[cand], return_std=True)
        best = max(ys[:len(hs)]); z = (m - best) / np.maximum(s, 1e-12)
        return cand[int(np.argmax((m - best) * norm.cdf(z) + s * norm.pdf(z)))]

    def observe(self, hp_idx: int, t_steps: int, val_loss: float,
                proc_val_losses: Optional[dict] = None, train: bool = True):
        """Record a completed evaluation."""
        self._in_flight.discard(hp_idx)
        combo = self._to_combo(t_steps)
        self._val_loss_history.setdefault(hp_idx, {})[combo] = val_loss
        if proc_val_losses:
            self._proc_val_loss_history.setdefault(hp_idx, {})[combo] = proc_val_losses
        self._eval_order.append((hp_idx, combo))
        self.algorithm.observe(hp_idx, combo, -val_loss, train=train)

    def check_and_extend_ranges(
        self,
        top_k: int = 5,
        boundary_frac: float = 0.2,
        trigger_count: int = 3,
        extend_factor: float = 3.0,
        n_new_candidates: int = 50,
        min_observations: int = 10,
        max_extensions: int = 3,
        params: list = None,
    ) -> dict:
        """
        Detect if the best results cluster at a search-space boundary and extend it.

        For each continuous HP, checks whether ``trigger_count`` of the ``top_k``
        best results have that HP's value within the top or bottom ``boundary_frac``
        of the range (in log-space for float_log/int_log, linearly otherwise).
        If the threshold is met and the HP has been extended fewer than
        ``max_extensions`` times, the range is extended by ``extend_factor`` in
        that direction and ``n_new_candidates`` new candidates are sampled
        *exclusively from the extension zone* (other HPs from their full range).

        The candidate pool, its encoding, and the DyHPO feature matrix are all
        updated in-place so the surrogate sees consistent features at the next
        suggest() call.

        Returns a dict  {param_name: {'direction': 'up'|'down',
                                      'old_bound': float, 'new_bound': float,
                                      'extension_count': int}}
        for every HP that was extended this call (empty if none).
        """
        n_obs = sum(len(v) for v in self._val_loss_history.values())
        if n_obs < min_observations:
            return {}

        results = self.all_results()
        if len(results) < top_k:
            return {}
        top_values_by_name = {
            entry['name']: [r['params'][entry['name']] for r in results[:top_k]]
            for entry in self.hp_space
        }

        extended = {}

        allowed = set(params) if params is not None else None

        for entry in self.hp_space:
            name    = entry['name']
            hp_type = entry['type']
            if hp_type == 'categorical':
                continue
            if allowed is not None and name not in allowed:
                continue
            if self._extension_count.get(name, 0) >= max_extensions:
                continue

            low, high = entry['low'], entry['high']
            top_vals  = top_values_by_name[name]

            if hp_type in ('float_log', 'int_log'):
                log_low  = math.log(low)
                log_high = math.log(high)
                log_range = log_high - log_low
                upper_thresh_log = log_high - boundary_frac * log_range
                lower_thresh_log = log_low  + boundary_frac * log_range
                n_near_upper = sum(1 for v in top_vals if math.log(v) >= upper_thresh_log)
                n_near_lower = sum(1 for v in top_vals if math.log(v) <= lower_thresh_log)
            else:
                lin_range    = high - low
                upper_thresh = high - boundary_frac * lin_range
                lower_thresh = low  + boundary_frac * lin_range
                n_near_upper = sum(1 for v in top_vals if v >= upper_thresh)
                n_near_lower = sum(1 for v in top_vals if v <= lower_thresh)

            if n_near_upper >= trigger_count:
                direction = 'up'
                old_bound = high
                if hp_type in ('float_log', 'int_log'):
                    new_bound = high * extend_factor
                else:
                    new_bound = high + (high - low) * (extend_factor - 1.0)
                if hp_type in ('int_log', 'int_uniform'):
                    new_bound = int(round(new_bound))
                    if new_bound <= high:
                        continue  # rounding collapsed the extension, skip
                entry['high'] = new_bound
            elif n_near_lower >= trigger_count:
                direction = 'down'
                old_bound = low
                if hp_type in ('float_log', 'int_log'):
                    new_bound = low / extend_factor
                else:
                    new_bound = low - (high - low) * (extend_factor - 1.0)
                if hp_type in ('int_log', 'int_uniform'):
                    new_bound = int(round(new_bound))
                    if new_bound >= low:
                        continue  # rounding collapsed the extension, skip
                if hp_type == 'int_log':
                    new_bound = max(1, new_bound)  # log-scale requires positive values
                    if new_bound >= low:
                        continue
                entry['low'] = new_bound
            else:
                continue

            self._extension_count[name] = self._extension_count.get(name, 0) + 1
            extended[name] = {
                'direction':       direction,
                'old_bound':       old_bound,
                'new_bound':       new_bound,
                'extension_count': self._extension_count[name],
            }

        if not extended:
            return {}

        # Sample new candidates from the extension zone only for each extended HP.
        # All other HPs are sampled from their current (possibly updated) full range.
        new_seed = (self.seed * 997 + sum(self._extension_count.values())) % (2 ** 31)
        ext_hp_space = []
        for entry in self.hp_space:
            name = entry['name']
            if name in extended:
                info = extended[name]
                e = dict(entry)
                if info['direction'] == 'up':
                    e['low']  = info['old_bound']
                    e['high'] = info['new_bound']
                else:
                    e['low']  = info['new_bound']
                    e['high'] = info['old_bound']
                ext_hp_space.append(e)
            else:
                ext_hp_space.append(entry)

        new_candidates_raw = _sample_candidates(ext_hp_space, n_new_candidates, new_seed)
        self.candidates_raw.extend(new_candidates_raw)

        # Re-encode the full (old + new) candidate pool with the updated hp_space.
        # MinMaxScaler is re-fit on the combined set, so features stay in [0,1].
        self.candidates_array, self.log_indicator = _encode_candidates(
            self.hp_space, self.candidates_raw
        )
        self.algorithm.hp_candidates = _preprocess_candidates(
            self.candidates_array, self.log_indicator
        )
        self.algorithm.nr_features = self.candidates_array.shape[1]

        return extended

    def _reencode(self):
        """Re-encode the whole candidate pool after it or hp_space changed (features stay in [0, 1])."""
        self.candidates_array, self.log_indicator = _encode_candidates(self.hp_space, self.candidates_raw)
        self.algorithm.hp_candidates = _preprocess_candidates(self.candidates_array, self.log_indicator)
        self.algorithm.nr_features = self.candidates_array.shape[1]

    def extend_range(self, name: str, low: float = None, high: float = None, n_new: int = 50) -> dict:
        """Widen one continuous HP's range on demand (check_and_extend_ranges needs more observations than a
        short search has) and sample ``n_new`` candidates in the added zone only, the other HPs over their
        full range. Observations are kept. Returns {'old': (low, high), 'new': (low, high)}, {} if unchanged."""
        entry = next(e for e in self.hp_space if e['name'] == name)
        assert entry['type'] != 'categorical', name
        old = (entry['low'], entry['high'])
        zones = []
        if high is not None and high > entry['high']:
            zones.append((entry['high'], high)); entry['high'] = high
        if low is not None and low < entry['low']:
            zones.append((low, entry['low'])); entry['low'] = low
        if not zones:
            return {}
        self._extension_count[name] = self._extension_count.get(name, 0) + 1
        for z, (lo, hi) in enumerate(zones):
            space = [dict(e, low=lo, high=hi) if e['name'] == name else e for e in self.hp_space]
            seed = (self.seed * 997 + sum(self._extension_count.values()) * 31 + z) % (2 ** 31)
            self.candidates_raw.extend(_sample_candidates(space, n_new, seed))
        self._reencode()
        return {'old': old, 'new': (entry['low'], entry['high'])}

    def add_observed(self, params: dict, t_steps: int, val_loss: float,
                     proc_val_losses: Optional[dict] = None) -> int:
        """Add a point evaluated outside this sweep (same target and fidelity) as a new candidate with its
        result, so the surrogate learns from it. Every HP must lie inside the current ranges."""
        for e in self.hp_space:
            v = params[e['name']]
            if e['type'] != 'categorical':
                assert e['low'] * (1 - 1e-9) <= v <= e['high'] * (1 + 1e-9), (e['name'], v, e['low'], e['high'])
        self.candidates_raw.append({e['name']: params[e['name']] for e in self.hp_space})
        self._reencode()
        hp_idx = len(self.candidates_raw) - 1
        self.observe(hp_idx, t_steps, val_loss, proc_val_losses, train=False)   # the next suggest() retrains
        return hp_idx

    def retract(self, hp_idx: int) -> bool:
        """Undo a trial that failed for a reason unrelated to its HPs (a full disk): drop its observations,
        imputed penalty included, and its diverged mark, so the point can be suggested again. True if
        anything was dropped. The surrogate retrains at the next suggest()."""
        had = hp_idx in self._val_loss_history or hp_idx in self.algorithm.diverged_configs
        self._val_loss_history.pop(hp_idx, None)
        self._proc_val_loss_history.pop(hp_idx, None)
        self._eval_order = [e for e in self._eval_order if e[0] != hp_idx]
        self.algorithm.observations.pop(hp_idx, None)
        self.algorithm.diverged_configs.discard(hp_idx)
        self._in_flight.discard(hp_idx)
        if had and self.algorithm.model is not None:
            self.algorithm._surrogate_stale = True
        return had

    def report_failure(self, hp_idx: int):
        """
        Called when a trial fails before observe().  Removes hp_idx from the
        in-flight set and marks it diverged so it won't be re-suggested.
        """
        self._in_flight.discard(hp_idx)
        self.algorithm.diverged_configs.add(hp_idx)

    def best_result(self) -> Optional[Tuple[dict, float]]:
        """Return (hp_params, val_loss) for the best completed evaluation, or None."""
        if not self._val_loss_history:
            return None
        best_hp   = min(self._val_loss_history,
                        key=lambda i: min(self._val_loss_history[i].values()))
        best_loss = min(self._val_loss_history[best_hp].values())
        return self.candidates_raw[best_hp], best_loss

    def all_results(self) -> List[dict]:
        """
        Return a list of result dicts, one per completed (hp_idx, combo) pair,
        sorted by val_loss ascending.

        Each dict has keys: hp_idx, val_loss, t_steps, params,
        and optionally proc_val_losses {ds_name: val_loss} if available.
        """
        records = []
        for hp_idx, obs_dict in self._val_loss_history.items():
            for combo, val_loss in obs_dict.items():
                t_steps = self._from_combo(combo)
                rec = {
                    'hp_idx':   hp_idx,
                    'val_loss': val_loss,
                    't_steps':  t_steps,
                    'params':   self.candidates_raw[hp_idx],
                }
                proc = self._proc_val_loss_history.get(hp_idx, {}).get(combo)
                if proc:
                    rec['proc_val_losses'] = proc
                records.append(rec)
        return sorted(records, key=lambda r: r['val_loss'])

    def all_results_chronological(self) -> List[dict]:
        """
        Same as all_results() but in observation order (for history plots).
        Entries from _eval_order that haven't been observed yet are skipped.
        """
        records = []
        for hp_idx, combo in self._eval_order:
            val_loss = self._val_loss_history.get(hp_idx, {}).get(combo)
            if val_loss is None:
                continue
            t_steps = self._from_combo(combo)
            rec = {
                'hp_idx':   hp_idx,
                'val_loss': val_loss,
                't_steps':  t_steps,
                'params':   self.candidates_raw[hp_idx],
            }
            proc = self._proc_val_loss_history.get(hp_idx, {}).get(combo)
            if proc:
                rec['proc_val_losses'] = proc
            records.append(rec)
        return records

    # ------------------------------------------------------------------
    # Persistence  (pickle on AFS with fcntl locking)
    # ------------------------------------------------------------------

    def save(self, path: str):
        """Pickle the sampler state (NOT the surrogate model — that uses its own checkpoint)."""
        alg = self.algorithm
        state = {
            'hp_space':          self.hp_space,
            'fidelity_grid':     self.fidelity_grid,
            'n_candidates':      self.n_candidates,
            'seed':              self.seed,
            'surrogate':         self.surrogate,
            'objective_scale':   self.objective_scale,
            'candidates_raw':    self.candidates_raw,
            'candidates_array':  self.candidates_array,
            'log_indicator':     self.log_indicator,
            # DyHPOAlgorithmND internal state
            'observations':      alg.observations,
            'initial_random_index': alg.initial_random_index,
            'best_value_observed':  alg.best_value_observed,
            'diverged_configs':  alg.diverged_configs,
            'budget_spent':      alg.budget_spent,
            'no_improvement_patience': alg.no_improvement_patience,
            'init_conf_indices': alg.init_conf_indices,
            # Raw val_loss history
            'val_loss_history':      self._val_loss_history,
            'proc_val_loss_history': self._proc_val_loss_history,
            'eval_order':            self._eval_order,
            # Range extension state
            'extension_count':       self._extension_count,
            'in_flight':             self._in_flight,
        }
        # Written IN PLACE under the caller's lock, not tmp + rename: on NFS another node can keep
        # resolving the name to the replaced file for seconds after a rename, load the state from
        # before this save, and suggest a configuration that is already in flight (seen on
        # CC-IN2P3: two wave-1 trials released together got the same hp index). A backup copy
        # guards against a crash mid-write; load() falls back to it.
        blob = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
        if os.path.exists(path):
            with open(path, 'rb') as src, open(path + '.bak', 'wb') as f:
                f.write(src.read()); f.flush(); os.fsync(f.fileno())
        with open(path, 'r+b' if os.path.exists(path) else 'wb') as f:
            f.write(blob); f.truncate(); f.flush(); os.fsync(f.fileno())

    @classmethod
    def load(cls, path: str, output_path: str = '.', force_cpu: bool = False) -> 'DyHPOSampler':
        """Restore a previously saved DyHPOSampler from a pickle file."""
        try:
            with open(path, 'rb') as f:
                state = pickle.load(f)
        except (EOFError, pickle.UnpicklingError):
            with open(path + '.bak', 'rb') as f:      # a save interrupted mid-write
                state = pickle.load(f)

        obj = cls.__new__(cls)
        obj.hp_space         = state['hp_space']
        obj.fidelity_grid    = state['fidelity_grid']
        obj.n_candidates     = state['n_candidates']
        obj.seed             = state['seed']
        obj.surrogate        = state.get('surrogate', 'dyhpo')
        obj.objective_scale  = state.get('objective_scale', 'auto')
        obj.candidates_raw   = state['candidates_raw']
        obj.candidates_array = state['candidates_array']
        obj.log_indicator    = state['log_indicator']
        obj._val_loss_history      = state['val_loss_history']
        obj._proc_val_loss_history = state.get('proc_val_loss_history', {})
        obj._eval_order            = state.get('eval_order', [])
        obj._extension_count       = state.get('extension_count', {})
        obj._in_flight             = state.get('in_flight', set())

        budget_dim = 1

        surrogate_config = {
            'nr_layers':           2,
            'nr_initial_features': obj.candidates_array.shape[1],
            'layer1_units':        64,
            'layer2_units':        128,
            'obs_embed_dim':       16,
            'batch_size':          64,
            'nr_epochs':           1000,
            'nr_patience_epochs':  10,
            'learning_rate':       0.001,
            'budget_dim':          budget_dim,
        }

        from sweep.dyhpo.hpo_method import DyHPOAlgorithmND
        alg = DyHPOAlgorithmND.__new__(DyHPOAlgorithmND)

        import torch, logging
        alg.dev                     = torch.device('cpu') if force_cpu else (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
        alg.seed                    = obj.seed
        alg.total_budget            = 10_000
        alg.output_path             = output_path
        alg.dataset_name            = 'amplitude_sweep'
        alg.logger                  = logging.getLogger(__name__)
        alg.log_indicator           = obj.log_indicator
        alg.nr_features             = obj.candidates_array.shape[1]
        alg.hp_candidates           = _preprocess_candidates(obj.candidates_array, obj.log_indicator)
        alg.init_conf_indices       = state['init_conf_indices']
        alg.observations            = state['observations']
        alg.initial_random_index    = state['initial_random_index']
        alg.best_value_observed     = state['best_value_observed']
        alg.diverged_configs        = state['diverged_configs']
        alg.budget_spent            = state['budget_spent']
        alg.no_improvement_patience = state['no_improvement_patience']
        alg.no_improvement_threshold = 20
        alg.budget_spent            = state['budget_spent']
        alg.suggest_time_duration   = 0
        alg.info_dict               = {}
        alg.surrogate_config        = surrogate_config
        alg.objective_scale         = obj.objective_scale

        # Rebuild axis_schedules, axis_fulls, all_combos, budget_dim
        t_steps_sched      = obj.fidelity_grid['t_steps']
        alg.axis_schedules = [t_steps_sched]
        alg.axis_fulls     = [float(t_steps_sched[-1])]
        alg.budget_dim     = 1
        alg.all_combos     = [(i,) for i in range(len(t_steps_sched))]

        # No surrogate is restored: none was ever saved (the checkpoint file this used to load did not exist, so it
        # silently ran an untrained one). DyHPOAlgorithmND.suggest() fits a fresh one on the observations.
        alg.model = None

        obj.algorithm = alg
        return obj

    # ------------------------------------------------------------------
    # Locked context manager for concurrent HTCondor jobs
    # ------------------------------------------------------------------

    @staticmethod
    @contextmanager
    def locked(state_path: str, output_path: str = '.'):
        """
        Acquire an exclusive file lock, load the sampler, yield it,
        then save and release.  Use for all suggest/observe calls.

        Example
        -------
        with DyHPOSampler.locked(state_path, output_path) as sampler:
            hp_idx, hp_params, t_steps = sampler.suggest()
        """
        # An atomic-mkdir lock (dirlock.py) on <state>.lockdir: flock on CC-IN2P3's NFS /sps answers ENOLCK on
        # some nodes (likelihoods 128f913; FA E3550, 2026-11-02), and a retried flock lost a finished trial's
        # observation before
        with dir_lock(state_path):
            # Locking the state file's own inode makes the NFS client drop its cached pages for it: the load
            # below then reads what the last holder wrote, not a stale copy (best effort: a failure here is
            # only a missed cache refresh, never a failed observe())
            if os.path.exists(state_path):
                with open(state_path, 'rb') as sf:
                    try:
                        fcntl.lockf(sf, fcntl.LOCK_SH)
                        fcntl.lockf(sf, fcntl.LOCK_UN)
                    except OSError:
                        pass
            sampler = DyHPOSampler.load(state_path, output_path)
            yield sampler
            sampler.save(state_path)


# ---------------------------------------------------------------------------
# Helper: preprocess raw candidate array for DyHPOAlgorithmND
# ---------------------------------------------------------------------------

def _preprocess_candidates(array: np.ndarray, log_indicator: List[bool]) -> np.ndarray:
    """Apply log transform + MinMax scaling (same logic as DyHPOAlgorithm._preprocess_hp_candidates)."""
    from sklearn.preprocessing import MinMaxScaler
    import math
    result = array.astype(float).copy()
    for i, is_log in enumerate(log_indicator):
        if is_log:
            result[:, i] = np.log(result[:, i])
    scaler = MinMaxScaler()
    return scaler.fit_transform(result)
