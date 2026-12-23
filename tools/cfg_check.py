"""Config check (loop_transfer_uudd step 40, analysis/loop_transfer_uudd/step40_design.txt rev 3): a run must see the
same data and preprocessing as its parent and its from-scratch control except where its arm declares a difference.

Library (base_experiment.full_run calls check_run) and CLI:
    python tools/cfg_check.py --item <study> [--pairs <json>]   every named pair of the item's runs, read from the sites'
        saved config.yaml files (one `site run` per site and chunk, never ssh), each run against its control and parent.
A pairs file is a list of {"run", "site", "control", "control_site"?, "declared": [keys]}, written by sweep/cfg_pairs.py
when a submitter sends the run. Exit 1: a difference outside the declared keys, or a pair that could not be read.
At run start (check_run when="start"): parent scope (property table and input keys) and each CFG_CONTROL's config.yaml
(all keys minus BOOK minus declared) are compared, recorded in <run_dir>/cfg_check.json; a control difference stops a
run's first segment only for an item in CALIBRATED_ITEMS (env CFG_ITEM; other items record) (base_experiment._cfg_check), a parent or previous-segment one only under cfg.cfg_check.stop true. At the end (when="end") the controls are compared again and only recorded.
"""
import argparse
import json
import os
import re
import subprocess
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the CLI: tools.* from the checkout
from tools.pool_names import is_loop_pool  # noqa: E402

# the run's bookkeeping: where it writes, its names and indices, its checkpoint steps, the step count it is told twice
BOOK = ("run_dir", "base_dir", "exp_name", "run_name", "warm_start_idx", "training.result_path", "training.is_dyhpo_run",
        "training.increment_steps", "training.save_model_at_steps", "training.save_model_at_steps_dir", "plot",
        "data.dataset", "data.amp_orders", "data.memmap_in_ram", "run_idx",   # filled at run time (first run of this script)
        "mlflow.", "jobid", "cfg_check.")   # mlflow paths under base_dir/exp_name; the job's id; this check's own block
SEGMENT = ("training.iterations",)   # a resumed segment's own counters, besides BOOK
PARENT = ("data.drop_properties", "data.species_onehot", "data.use_PIDs", "use_PIDs", "data.spin_onehot", "data.color_onehot",
          "data.generation_", "data.prop_is_massless", "data.standardize_props", "data.mass_from_momenta",
          "data.coupling_scalars", "data.internal_mass", "data.offshell_stats", "data.input_stats", "data.no_props",
          "data.incl_fvs", "data.trafos", "data.amp_trafos", "data.particle_order", "data.alphas_input",
          "data.signedlog_quantile", "data.shared_standardization", "data.preprocess_per_dataset",
          "data.resonance_per_event", "data.offshell_per_event", "data.target_propagator")


# Items whose CFG_CONTROL comparison was calibrated on their run pairs; only their runs stop on a control difference
# (base_experiment._cfg_check, item from env CFG_ITEM set by sweep/cfg_pairs.add_env). A study joins this set after its
# pairs pass `tools/cfg_check.py --item <study>`.
CALIBRATED_ITEMS = {"loop_transfer_uudd"}

def same(k, a, b):
    """equal as written; training.lr to 1e-6 relative (the control's config rounds it, 1e-9 apart on the first run)"""
    if k == "training.lr" and a is not None and b is not None:
        return abs(float(a) - float(b)) <= 1e-6 * abs(float(a))
    if k == "data.train_draw" and {str(a), str(b)} <= {"None", "prefix"}:   # no key (pre-D907) reads the first rows
        return True
    root = lambda v: re.sub(r"^\S*?/(runs|recipes)/", r"\1/", str(v))   # a site's absolute checkout path = ${PROJECT_DIR}/
    return root(a) == root(b)


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{p}{k}.") if isinstance(v, dict) else {f"{p}{k}": v})
    return out


def parent_scope(k):
    return k.startswith(PARENT) or "tokenizer" in k or "mass_scale" in k or "momentum_scale" in k or "mom_scale" in k


def declared_key(k, declared):
    """a declared key names itself and its children; one ending in _ names every key with that prefix (data.input_stats_:
    no * in an env value, a shell would expand it)"""
    return any(k == d or k.startswith(d + ".") or (d.endswith("_") and k.startswith(d)) for d in declared)


def pool_targets(c):
    """{pool: (trains on V/B, R factor applied)} as the run builds its target (experiment._vb_pool, _tree_on_r, the R
    loop at experiment.py:2639 and data_mmap.py:1347/1364), from the saved data.dataset; None without it"""
    ds = c.get("data.dataset")
    if not isinstance(ds, list):
        return None
    tob, tree_r, fac = (bool(c.get(f"data.{k}", False)) for k in ("target_over_born", "target_over_born_tree_r",
                                                                    "target_physics_factor"))
    on_r = [str(x) for x in (c.get("data.target_over_born_on_r") or [])]
    out = {}
    for n in map(str, ds):
        on_r_tree = tree_r and (not is_loop_pool(n) or n in on_r)
        vb_pool = tob and tree_r and is_loop_pool(n) and n not in on_r
        out[n] = (tob and not on_r_tree, fac and not vb_pool)
    return out


def factor_read(c):
    """target_physics_factor read beyond the R factor: the head map of an own-stats fine-tune
    (base_experiment._map_head_to_own_stats) and the asym input's data factor (experiment.py:1810-1826, 2873)"""
    ft_own = (c.get("fine_tune.pretrained_path") and str(c.get("fine_tune.target_stats", "parent")) == "own"
              and c.get("fine_tune.map_head", True) is not False)
    return bool(ft_own or c.get("model.input_asym_factor", False)
                or str(c.get("model.input_asym_regular_target", "none")) == "emission")


INERT = "inert on this run's pools (data.dataset): "   # a read of the run on another pool is not covered


def inert_keys(run, ref):
    """-> (keys whose difference changes nothing the two runs compute, a derived stop or None). tree_r/on_r only choose
    the pools on R; with no pool on R on either side the data.target_physics_* keys act on nothing (the factor itself
    unless factor_read). Either side without data.dataset, or other pools: nothing inert (raw comparison)."""
    ta, tb = pool_targets(run), pool_targets(ref)
    if ta is None or tb is None or set(ta) != set(tb):   # other pools (data.dataset is BOOK): the raw comparison
        return {}, None
    if ta != tb:
        return {}, ["target per pool (V/B, R) (derived)", ta, tb]
    keys = {"data.target_over_born_tree_r": "same target per pool", "data.target_over_born_on_r": "same target per pool"}
    if not any(r for _, r in ta.values()):
        for k in set(run) | set(ref):
            if k.startswith("data.target_physics_") and (k != "data.target_physics_factor"
                                                          or not (factor_read(run) or factor_read(ref))):
                keys[k] = "no pool on R on either side"
    return keys, None


def compare(run, ref, declared=(), scope=None, skip=BOOK):
    """run, ref: flat configs. -> dict(stop=[[key, run value, ref value]] differing, in scope, not declared;
    declared=[...] differing on a declared key; notes=[keys on one side only, out-of-scope model.* differences, and
    the target keys inert on the runs' pools (inert_keys)])"""
    out = dict(stop=[], declared=[], notes=[])
    inert, dstop = inert_keys(run, ref) if scope is None else ({}, None)
    if dstop:
        out["stop"].append(dstop)
    for k in sorted(set(run) | set(ref)):
        if k.startswith(skip):
            continue
        if k in inert and k in run and k in ref and not same(k, run[k], ref[k]) and not declared_key(k, declared):
            out["notes"].append(f"{k}: {run[k]!r} vs {ref[k]!r}, {INERT}{inert[k]}")
            continue
        if k not in run or k not in ref:
            out["notes"].append(f"{k}: only in {'run' if k in run else 'reference'}")
        elif not same(k, run[k], ref[k]):
            if declared_key(k, declared):
                out["declared"].append([k, run[k], ref[k]])
            elif scope is None or scope(k):
                out["stop"].append([k, run[k], ref[k]])
            elif k.startswith("model."):
                out["notes"].append(f"{k}: {run[k]!r} vs {ref[k]!r}")
    return out


def _load(path):
    with open(path) as f:
        return flat(yaml.safe_load(f))


def parent_config_path(cfg):
    p = (cfg.get("fine_tune.pretrained_path") if isinstance(cfg, dict) else None)
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(os.path.expandvars(str(p))))), "config.yaml") if p else None


SKIP = "data.diagram_skip_loop_lines"


def parent_dir(c):
    pc = parent_config_path(c)
    return os.path.dirname(pc) if pc else None


def stats_skip(d):
    """diagram_skip_loop_lines as <d>/data_stats.json records it (the value the run used; a key missing: False, as
    experiment.py:2266 reads it); None without a readable file"""
    p = os.path.join(d, "data_stats.json") if d else None
    try:
        with open(p) as f:
            return bool(json.load(f).get("diagram_skip_loop_lines", False))
    except Exception:   # any unreadable file resolves to None, never an error that drops the whole check
        return None


def resolve_skip(c, own, parent):
    """data.diagram_skip_loop_lines null as init_data resolves it (experiment.py:811, 2264): the run's own
    data_stats.json (`own`) when written; else a fine-tune's parent's (`parent`; unknown: left null, the raw difference
    stops); else a new run's True. Any chain depth: each data_stats.json holds the value its run used."""
    if SKIP not in c or c[SKIP] is not None:
        return c
    v = own if own is not None else (parent if c.get("fine_tune.pretrained_path") else True)
    return {**c, SKIP: v}


SAME_DRAW = "draws the same first weights if the model code and input width are unchanged"


def origin(path, cfg, load):
    """(run dir, seed, flat config) of the run whose random draw the weights of the run at `path` descend from: itself
    without a parent, or with fresh weights through the fine-tune path (shrink_perturb [0, x]: seed + 1,
    base_experiment._shrink_perturb); else its parent's. load(config path) -> flat config or None. None: a null seed, an
    unreadable config, or more than 10 parents (a loop)."""
    for _ in range(10):
        if cfg is None or cfg.get("seed") is None:
            return None
        sp, pc = cfg.get("fine_tune.shrink_perturb"), parent_config_path(cfg)
        fresh = bool(sp) and float(sp[0]) == 0
        if fresh or not pc:
            return path, int(cfg["seed"]) + fresh, cfg
        path, cfg = os.path.dirname(pc), load(pc)
    return None


def shared_start(run, oa, ref, ob):
    """the note on a compared pair (origins oa, ob) when the one that draws its own first weights draws those the other
    descends from; else None (the parent itself, two own draws at one seed are paired by design, two fine-tunes have no fresh side)"""
    if not oa or not ob or oa[1] != ob[1] or oa[0] == ob[0] or (oa[0] == run) == (ob[0] == ref):
        return None
    (fresh, x), (tuned, o) = ((run, oa), (ref, ob)) if oa[0] == run else ((ref, ob), (run, oa))
    a, b = x[2], o[2]
    diff = sorted(k for k in set(a) | set(b) if (k.startswith("model.") or k == "training.dtype") and not same(k, a.get(k), b.get(k)))
    tail = f"its model config differs in {', '.join(diff)}: check the start" if diff else SAME_DRAW
    return f"{fresh} is at seed {x[1]}, that of {o[0]}, which {tuned} descends from: {tail}"


def check_run(cfg, prev=None, run_dir=None, when="start", env=None, prev_error=None):
    """cfg: the run's config as a plain nested dict (as _save_config writes it); prev: the previous segment's
    config.yaml as a dict (a resumed run) or None. Writes <run_dir>/cfg_check.json and returns the record; record["stop"]
    is the list of undeclared differences (empty when the run may go on). Never raises on an unreadable reference."""
    env = os.environ if env is None else env
    run = flat(cfg)
    # the run's own data_stats.json is what it reads only on a warm start (experiment.py:2168) or once it has run (end)
    own = stats_skip(run_dir) if when != "start" or run.get("warm_start_idx") is not None else None
    run = resolve_skip(run, own, stats_skip(parent_dir(run)))
    declared = [x for x in env.get("CFG_DECLARED", "").split(",") if x]
    rec = dict(when=when, declared=declared, parent=None, controls={}, segment=None, errors=[], stop=[], notes=[])
    if prev_error:
        rec["errors"].append(prev_error)
    path = os.path.join(run_dir, "cfg_check.json") if run_dir else None
    if str(run.get("training.heterosc_sigma_only")) == "True":   # the sigma stage reads the run's own best model: checked by the main run
        rec["skipped"] = "sigma stage: checked by the main run"
    else:
        if when == "start":
            pc = parent_config_path(run)
            if pc:
                try:
                    r = compare(run, _load(pc), declared, parent_scope)
                    rec["parent"] = dict(path=pc, **r)
                    rec["stop"] += [["parent"] + x for x in r["stop"]]
                except FileNotFoundError:
                    rec["parent"] = dict(path=pc, found=False)
                    rec["stop"].append(["parent", "fine_tune.pretrained_path", "parent config not found", pc])
                except Exception as e:   # an unreadable file is a record, never a stop
                    rec["errors"].append(f"parent {pc}: {e!r}")
            if prev is not None:
                pv = flat(prev)
                r = compare(run, resolve_skip(pv, stats_skip(run_dir), stats_skip(parent_dir(pv))), declared, None,
                            BOOK + SEGMENT)
                rec["segment"] = r
                rec["stop"] += [["previous segment"] + x for x in r["stop"]]
        for c in [x for x in env.get("CFG_CONTROL", "").split(",") if x]:
            cp = os.path.join(c, "config.yaml")
            if not os.path.exists(cp):
                rec["controls"][c] = dict(found=False)
                continue
            try:
                cd = []
                if os.path.exists(os.path.join(c, "cfg_check.json")):
                    cd = json.load(open(os.path.join(c, "cfg_check.json"))).get("declared", [])
                ctl = _load(cp)
                r = compare(run, resolve_skip(ctl, stats_skip(c), stats_skip(parent_dir(ctl))), list(declared) + list(cd))
                rec["controls"][c] = dict(found=True, **r)
                rec["stop"] += [[c] + x for x in r["stop"]]
            except Exception as e:
                rec["errors"].append(f"control {c}: {e!r}")
    if when == "start" and rec["parent"]:   # a note only: an error here leaves the record's `stop` as it is
        try:
            o = origin(run_dir, run, lambda p: _load(p) if os.path.exists(p) else None)
            if o and o[0] != run_dir:
                rec["parent_seed"] = [o[1], o[0]]
                print(f"CFG_CHECK PARENT_SEED {o[1]} {o[0]}: a from-scratch run at seed {o[1]} with {o[0]}'s model config {SAME_DRAW}", flush=True)
        except Exception as e:
            rec["errors"].append(f"parent seed: {e!r}")
    if when == "end":   # record only: the start's record stays, the end's difference is added
        old = json.load(open(path)) if path and os.path.exists(path) else {}
        diff = [k for c in rec["controls"].values() for k in [x[0] for x in c.get("stop", [])]]
        old["end"] = dict(controls=rec["controls"], diff=diff, errors=rec["errors"], skipped=rec.get("skipped"))
        rec_out = old
        if diff:
            print(f"CFG_CHECK DIFF {' '.join(sorted(set(diff)))}", flush=True)
    else:
        rec_out = rec
    if path and (rec["parent"] or rec["controls"] or rec["segment"] or rec["errors"] or rec.get("skipped")):   # nothing compared: no file (inode quota)
        os.makedirs(run_dir, exist_ok=True)
        with open(path, "w") as f:
            json.dump(rec_out, f, indent=1, default=str)
    return rec


# ---- --item: the same comparisons over saved configs read from the sites ----

def fetch(site, paths, chunk=40):
    """{path: flat config or None} for config.yaml paths on one site: `site run` (a login-node read), `chunk` files a call.
    A data_stats.json path gives only its diagram_skip_loop_lines ({} when the file lacks it), never the whole file."""
    out = {}
    key = '"diagram_skip_loop_lines": *[a-z]*'
    for i in range(0, len(paths), chunk):
        ps = paths[i:i + chunk]
        cmd = (f"for f in {' '.join(ps)}; do echo @@@ $f; case $f in *data_stats.json) "
               f"grep -o '{key}' $f 2>/dev/null || {{ [ -f $f ] && echo '{{}}'; }};; *) cat $f 2>/dev/null;; esac; done")
        txt = subprocess.run(["site", "run", site, "FA", "--", cmd], capture_output=True, text=True, timeout=300).stdout
        for blk in txt.split("@@@ ")[1:]:
            p, _, body = blk.partition("\n")
            body = re.sub(r"\nCCORCH_GPU.*", "", body)
            if p.strip().endswith("data_stats.json") and body.strip().startswith('"'):
                body = "{" + body.strip() + "}"
            try:
                d = yaml.safe_load(body) if body.strip() else None
                out[p.strip()] = flat(d) if isinstance(d, dict) else None
            except yaml.YAMLError:
                out[p.strip()] = None
    return out


def item_check(pairs, fetcher=fetch):
    """pairs: list of {run, site, control, control_site?, declared}. Reads every run's, control's and parent's
    config.yaml (parents after the runs, on the run's site). -> (report lines, number of problems)"""
    need = {}
    for p in pairs:
        need.setdefault(p["site"], set()).add(f"{p['run']}/config.yaml")
        for c in filter(None, [p.get("control")] if isinstance(p.get("control"), str) else p.get("control") or []):
            need.setdefault(p.get("control_site", p["site"]), set()).add(f"{c}/config.yaml")
    got = {s: fetcher(s, sorted(ps)) for s, ps in need.items()}
    rel = lambda x: re.sub(r"^\S*?/(runs|recipes)/", r"\1/", x)   # absolute path on the site: relative to the checkout
    par = {}
    for p in pairs:
        r = (got[p["site"]].get(f"{p['run']}/config.yaml"))
        pc = parent_config_path(r) if r else None
        if pc:
            par.setdefault(p["site"], set()).add(rel(pc))
    for s, cs in got.items():   # each fetched run's and control's data_stats.json and its parent's (resolve_skip)
        for cp, c in list(cs.items()):
            if c is not None and cp.endswith("/config.yaml"):
                par.setdefault(s, set()).add(cp[:-len("config.yaml")] + "data_stats.json")
                if parent_dir(c):
                    par[s].add(rel(parent_dir(c)) + "/data_stats.json")
    for s, ps in par.items():
        got[s].update(fetcher(s, sorted(ps)))

    for _ in range(10):   # the ancestors of runs and controls up to the first from-scratch run, each on its run's site
        more = {s: {rel(parent_config_path(c)) for c in cs.values() if c and parent_config_path(c)} - set(cs) for s, cs in got.items()}
        if not any(more.values()):
            break
        for s, ps in more.items():
            if ps:
                got[s].update({**dict.fromkeys(ps), **fetcher(s, sorted(ps))})

    def org(site, path):
        o = origin(path, got[site].get(f"{path}/config.yaml"), lambda cp: got[site].get(rel(cp)))
        return o and (rel(o[0]), *o[1:])

    def sk(site, d):
        st = got[site].get(f"{d}/data_stats.json")
        return None if st is None else bool(st.get("diagram_skip_loop_lines", False))

    def res(site, cp):
        c = got[site].get(cp)
        return None if c is None else resolve_skip(c, sk(site, cp[:-len("/config.yaml")]),
                                                   sk(site, rel(parent_dir(c))) if parent_dir(c) else None)
    lines, bad = [], 0
    for p in pairs:
        run = res(p["site"], f"{p['run']}/config.yaml")
        if run is None:
            lines.append(f"UNCHECKED {p['run']} ({p['site']}): config.yaml not found"); bad += 1
            continue
        if str(run.get("training.heterosc_sigma_only")) == "True":   # as check_run: the main run is the one checked
            lines.append(f"skip {p['run']}: sigma stage, checked by the main run")
            continue
        ds = p.get("declared", [])
        refs = [("parent", re.sub(r"^\S*?/(runs|recipes)/", r"\1/", parent_config_path(run)), p["site"], parent_scope)] if parent_config_path(run) else []
        cs = p.get("control") or []
        refs += [("control", f"{c}/config.yaml", p.get("control_site", p["site"]), None) for c in ([cs] if isinstance(cs, str) else cs)]
        for kind, rp, site, scope in refs:
            ref = res(site, rp) if kind == "control" else got[site].get(rp)
            if ref is None:
                lines.append(f"UNCHECKED {p['run']} against {kind} {rp} ({site}): not found"); bad += 1
                continue
            r = compare(run, ref, ds, scope)
            for k, a, b in r["stop"]:
                lines.append(f"DIFF {p['run']} vs {kind} {rp}: {k}: {a!r} vs {b!r}"); bad += 1
            for k in r["notes"]:
                lines.append(f"note {p['run']} vs {kind}: {k}")
            if kind == "control":
                d = os.path.dirname(rp)
                try:
                    n = shared_start(p["run"], org(p["site"], p["run"]), d, org(site, d))
                except (TypeError, ValueError) as e:   # a malformed seed or shrink_perturb
                    n = f"shared start not read: {e!r}"
                if n:
                    lines.append(f"note {n}")
            lines.append(f"{'ok  ' if not r['stop'] else 'FAIL'} {p['run']} vs {kind} {rp} ({len(r['declared'])} declared keys differ)")
    return lines, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--item", required=True)
    ap.add_argument("--pairs", default=None, help="default sweeps_local/cfg_pairs_<item>.json")
    a = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pairs = json.load(open(a.pairs or f"{root}/sweeps_local/cfg_pairs_{a.item}.json"))
    lines, bad = item_check(pairs)
    print("\n".join(lines))
    print(f"CFG_CHECK_ITEM {a.item} {len(pairs)} pairs, {bad} problems")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
