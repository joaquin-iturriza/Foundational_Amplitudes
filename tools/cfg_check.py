"""Config check (loop_transfer_uudd step 40, analysis/loop_transfer_uudd/step40_design.txt rev 3): a run must see the
same data and preprocessing as its parent and its from-scratch control except where its arm declares a difference.

Library (base_experiment.full_run calls check_run) and CLI:
    python tools/cfg_check.py --item <study> [--pairs <json>]   every named pair of the item's runs, read from the sites'
        saved config.yaml files (one `site run` per site and chunk, never ssh), each run against its control and parent.
A pairs file is a list of {"run", "site", "control", "control_site"?, "declared": [keys]}, written by sweep/cfg_pairs.py
when a submitter sends the run. Exit 1: a difference outside the declared keys, or a pair that could not be read.
At run start (check_run when="start"): parent scope (property table and input keys) and each CFG_CONTROL's config.yaml
(all keys minus BOOK minus declared) are compared; cfg.cfg_check.stop true stops the run on a difference (default false:
recorded in <run_dir>/cfg_check.json). At the end (when="end") the controls are compared again and only recorded.
"""
import argparse
import json
import os
import re
import subprocess
import sys

import yaml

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


def compare(run, ref, declared=(), scope=None, skip=BOOK):
    """run, ref: flat configs. -> dict(stop=[[key, run value, ref value]] differing, in scope, not declared;
    declared=[...] differing on a declared key; notes=[keys on one side only, and out-of-scope model.* differences])"""
    out = dict(stop=[], declared=[], notes=[])
    for k in sorted(set(run) | set(ref)):
        if k.startswith(skip):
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


def check_run(cfg, prev=None, run_dir=None, when="start", env=None, prev_error=None):
    """cfg: the run's config as a plain nested dict (as _save_config writes it); prev: the previous segment's
    config.yaml as a dict (a resumed run) or None. Writes <run_dir>/cfg_check.json and returns the record; record["stop"]
    is the list of undeclared differences (empty when the run may go on). Never raises on an unreadable reference."""
    env = os.environ if env is None else env
    run = flat(cfg)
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
                r = compare(run, flat(prev), declared, None, BOOK + SEGMENT)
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
                r = compare(run, _load(cp), list(declared) + list(cd))
                rec["controls"][c] = dict(found=True, **r)
                rec["stop"] += [[c] + x for x in r["stop"]]
            except Exception as e:
                rec["errors"].append(f"control {c}: {e!r}")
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
    """{path: flat config or None} for config.yaml paths on one site: `site run` (a login-node read), `chunk` files a call"""
    out = {}
    for i in range(0, len(paths), chunk):
        ps = paths[i:i + chunk]
        cmd = f"for f in {' '.join(ps)}; do echo @@@ $f; cat $f 2>/dev/null; done"
        txt = subprocess.run(["site", "run", site, "FA", "--", cmd], capture_output=True, text=True, timeout=300).stdout
        for blk in txt.split("@@@ ")[1:]:
            p, _, body = blk.partition("\n")
            body = re.sub(r"\nCCORCH_GPU.*", "", body)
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
    par = {}
    for p in pairs:
        r = (got[p["site"]].get(f"{p['run']}/config.yaml"))
        pc = parent_config_path(r) if r else None
        if pc:   # absolute path on the site: relative to the checkout again
            par.setdefault(p["site"], set()).add(re.sub(r"^\S*?/(runs|recipes)/", r"\1/", pc))
    for s, ps in par.items():
        got[s].update(fetcher(s, sorted(ps)))
    lines, bad = [], 0
    for p in pairs:
        run = got[p["site"]].get(f"{p['run']}/config.yaml")
        if run is None:
            lines.append(f"UNCHECKED {p['run']} ({p['site']}): config.yaml not found"); bad += 1
            continue
        ds = p.get("declared", [])
        refs = [("parent", re.sub(r"^\S*?/(runs|recipes)/", r"\1/", parent_config_path(run)), p["site"], parent_scope)] if parent_config_path(run) else []
        cs = p.get("control") or []
        refs += [("control", f"{c}/config.yaml", p.get("control_site", p["site"]), None) for c in ([cs] if isinstance(cs, str) else cs)]
        for kind, rp, site, scope in refs:
            ref = got[site].get(rp)
            if ref is None:
                lines.append(f"UNCHECKED {p['run']} against {kind} {rp} ({site}): not found"); bad += 1
                continue
            r = compare(run, ref, ds, scope)
            for k, a, b in r["stop"]:
                lines.append(f"DIFF {p['run']} vs {kind} {rp}: {k}: {a!r} vs {b!r}"); bad += 1
            for k in r["notes"]:
                lines.append(f"note {p['run']} vs {kind}: {k}")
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
