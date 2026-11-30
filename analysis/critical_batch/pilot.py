"""critical_batch step 6 (D623): the one-run-per-batch pilot at a setting's tuned hyperparameters, repeated over seeds.

    python analysis/critical_batch/pilot.py submit <site> [--smoke] [--interactive] [--only pre|zng]   -> site submit, data/pilot_manifest.json
    python analysis/critical_batch/pilot.py collect [--smoke]  -> data/pilot_raw.json (every pilot result, on CC)
    python analysis/critical_batch/pilot.py failed_logs        -> data/pilot_failed.json (curves of FAILED runs, from their logs)
    python analysis/critical_batch/pilot.py read               -> data/pilot_read.json

Pretraining: the scan's hp1333 (the batch-16384 best; warmup equal in steps, so its warmup_frac is the batch's own)
at the 5 scan batches, seeds 43/44 (seed 42 is the scan's own trial, cbs_trials.json). Each run is labelled
hp_idx = seed x 10000 + 1333, so per-seed runs never share a run dir or a result file, and cbs_read.fixed_hp reads
each seed as its own set. Z+4g: per arm the best trial of its batch-2048 50-epoch search (D563) at batches 128..2048
for 50 epochs, seeds 42/43/44 (seed 42 at 2048 is that trial), hp_idx = seed x 100000 + batch.
Every run's config.yaml is diffed against its reference run's (the scan's trial_1333 / the D563 best trial): keys
other than the seed, batch, steps and paths differing fail the collection."""
import json, os, re, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
MANIFEST, RAW, OUT = (os.path.join(HERE, "data", f) for f in ("pilot_manifest.json", "pilot_raw.json", "pilot_read.json"))

BATCHES = (2048, 4096, 8192, 16384, 32768)
T_PRE = {2048: 34112, 4096: 17056, 8192: 8528, 16384: 4264, 32768: 4264}   # sweep_config_cbs_b<B>.yaml t_steps
# hp1333 as runs/cbs_b<B>/trial_1333/config.yaml holds it (read on CC 2026-11-29); warmup_frac scales with 1/steps
HP1333 = {"training.lr": 8.246561e-3, "training.muon_weight_decay": 0.01451547,
          "training.regularization_lambda": 8.398127e-7, "training.cosanneal_eta_min": 1.127397e-8,
          "ema": "true", "training.ema_decay": 0.968325}
WF1333 = {2048: 0.01121313, 4096: 0.02242625, 8192: 0.0448525, 16384: 0.089705, 32768: 0.089705}
HP3 = {1860: ({"training.lr": 2.196577e-3, "training.muon_weight_decay": 0.02796892,
                "training.regularization_lambda": 4.685537e-8, "training.cosanneal_eta_min": 4.115949e-9,
                "ema": "true", "training.ema_decay": 0.9831303},
               {2048: 0.02385546, 4096: 0.04771092, 8192: 0.09542185, 16384: 0.1908437, 32768: 0.1908437}),
       353: ({"training.lr": 1.172321e-2, "training.muon_weight_decay": 0.01122899,
              "training.regularization_lambda": 8.243626e-8, "training.cosanneal_eta_min": 1.13953e-8,
              "ema": "false", "training.ema_decay": 0.9805811},
             {2048: 0.01860508, 4096: 0.03721016, 8192: 0.07442032, 16384: 0.1488406, 32768: 0.1488406})}
LIMIT_PRE = {2048: "07:45:00", 4096: "04:20:00", 8192: "02:35:00", 16384: "01:45:00", 32768: "03:15:00"}
ZB = (128, 256, 512, 1024, 2048)
ZSW = {"muon": "tp_zng_d1e4_muon_b2048_ep50_zgggg", "adam": "tp_zng_d1e4_adam_b2048_ep50_zgggg",
       "Fn": "ftmech_zng4g_ftnoset_b2048_ep50"}
SEEDS_PRE, SEEDS_Z = (43, 44), (42, 43, 44)
SMOKE = 90000000
# design thresholds (plan design critical_batch, 2026-11-29): the factor-2 bar (the scan's trial bootstrap at -2.08),
# the 1.22 bar of D563 (r = best 2048 / best 128 above it: the small batch wins)
BAR_BCRIT, BAR_R = 2.0, 1.22
ALLOWED = re.compile(r"^(seed|run_dir|run_name|exp_name|base_dir|training\.(result_path|iterations|increment_steps|batchsize)"
                     r"|hydra\..*)$")


def z_best(arm):
    """(hp_idx, hp, run_dir) of the best trial of the arm's batch-2048 50-epoch search (lowest val_loss)."""
    st = json.load(open(os.path.join(ROOT, "sweeps_local", ZSW[arm], "driver_state.json")))["trials"]
    t = min((v for v in st.values() if v.get("val_loss") is not None), key=lambda v: v["val_loss"])
    rd = next(json.load(open(os.path.join(ROOT, "sweeps_local", ZSW[arm], "results", f)))["run_dir"]
              for f in os.listdir(os.path.join(ROOT, "sweeps_local", ZSW[arm], "results")) if f.startswith(f"hp{t['hp_idx']:04d}_"))
    return t["hp_idx"], t["hp"], rd


def jobs(smoke=False):
    """One dict per run: sweep config, label, steps, hp overrides, time limit, mem, cpus."""
    out = []
    for s in SEEDS_PRE:
        for b in BATCHES:
            out.append({"kind": "pre", "B": b, "seed": s, "config": f"sweep/sweep_config_cbs_pilot_b{b}.yaml",
                        "hp_idx": s * 10000 + 1333, "t_steps": T_PRE[b], "time": LIMIT_PRE[b], "mem": "32G", "cpus": 5,
                        "gpu_min_mem": "24G",
                        "hp": {**HP1333, "training.cosanneal_warmup_frac": WF1333[b], "seed": s}})
    for h, (hp, wf) in HP3.items():   # step 7: the other two initial-design sets, labelled seed x 10000 + h
        for s in SEEDS_PRE:
            for b in BATCHES:
                out.append({"kind": "pre", "arm": f"hp{h}", "B": b, "seed": s, "config": f"sweep/sweep_config_cbs_pilot_b{b}.yaml",
                            "hp_idx": s * 10000 + h, "t_steps": T_PRE[b], "time": LIMIT_PRE[b], "mem": "32G", "cpus": 5,
                            "gpu_min_mem": "24G", "hp": {**hp, "training.cosanneal_warmup_frac": wf[b], "seed": s}})
    for arm in ZSW:
        h, hp, _ = z_best(arm)
        for s in SEEDS_Z:
            for b in ZB:
                if s == 42 and b == 2048:
                    continue   # the search's own best trial
                out.append({"kind": "zng", "arm": arm, "B": b, "seed": s, "config": f"sweep/sweep_config_cbs_pilot_zng_{arm}.yaml",
                            "hp_idx": s * 100000 + b, "t_steps": 500000 // b, "time": "00:40:00", "mem": "32G", "cpus": 4,
                            "hp": {**hp, "training.batchsize": b, "seed": s}})
    if smoke:   # one run per launch path, a few validations, its own label (9e7 + the run's) so it takes no run's dir
        pre = next(j for j in out if j["kind"] == "pre" and j["B"] == 2048 and j["seed"] == 43)
        fn = next(j for j in out if j["kind"] == "zng" and j["arm"] == "Fn" and j["B"] == 512 and j["seed"] == 43)
        return [dict(j, hp_idx=SMOKE + j["hp_idx"], t_steps=t, time="00:30:00", smoke=True) for j, t in ((pre, 170), (fn, 100))]
    return out


def label(j, smoke=False):
    return f"{j['kind']}|{j.get('arm', 'pre')}|{j['B']}|s{j['seed']}" + ("|smoke" if smoke else "")


def submit(site, smoke=False, only=None):   # the caller syncs the site first (site sync): the manifest it writes dirties the tree
    man = json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {}
    for j in jobs(smoke):
        if only and only not in (j["kind"], j.get("arm")):
            continue
        lab = label(j, smoke)
        if lab in {v["label"] for v in man.values()} and "--force" not in sys.argv:
            continue   # submitted already: same run dir and result name, a resubmit would overwrite it
        args = ["site", "submit", site, "FA", "sweep/trial_job.sh", "--no-sync", *(["--interactive"] if "--interactive" in sys.argv else []), "--item", "critical_batch", "--note", f"cbs_pilot {lab}",
                f"--hdr=--mem={j['mem']}", f"--hdr=--time={j['time']}", f"--hdr=--cpus-per-task={j['cpus']}",
                f"--hdr=--job-name=cbs_pilot_{j['hp_idx']}", "--disk-gb", "0.1"]   # run dirs 0.7-65 MB (du on CC, the scan trial_1333 and D563 trials)
        if j.get("gpu_min_mem"):
            args.append(f"--hdr=--gpu-min-mem={j['gpu_min_mem']}")
        args += ["--", "--sweep-config", j["config"], "--detached", "--trial-idx", "0", "--hp-idx", str(j["hp_idx"]),
                 "--t-steps", str(j["t_steps"])] + [a for k, v in j["hp"].items() for a in ("--hp", f"{k}={v}")]
        r = subprocess.run(args, capture_output=True, text=True, timeout=600)
        m = re.search(r"\brun\s+(\S+)", r.stdout + r.stderr)
        if not m:
            raise RuntimeError(f"{lab}: no run id\n{r.stdout}\n{r.stderr}")
        man[m.group(1)] = dict(j, label=lab)
        json.dump(man, open(MANIFEST, "w"), indent=1)
        print(m.group(1), lab, flush=True)


REMOTE = r'''
import glob, json, os, re, sys, yaml
sys.path.insert(0, "sweep")
from run_trial import load_config, _sweep_dirs
def flat(d, p=""):
    o = {}
    for k, v in (d or {}).items():
        o.update(flat(v, p + str(k) + ".") if isinstance(v, dict) else {p + str(k): v})
    return o
out = {}
for a in sys.argv[1:]:
    cfgp, reft = a.split("#")
    cfg = load_config(cfgp)
    name = cfg["sweep_name"]
    for f in sorted(glob.glob(os.path.join(_sweep_dirs(cfg, name)[1], "results", "hp*_t*.json"))):
        h, t = map(int, re.match(r"hp(\d+)_t(\d+)_", os.path.basename(f)).groups())
        r = json.load(open(f))
        refc = flat(yaml.safe_load(open(os.path.join(reft.replace("HP", f"{h % 10000:04d}"), "config.yaml"))))
        rd = r.get("run_dir") or f"runs/{name}/trial_{h:04d}"
        try:
            c = flat(yaml.safe_load(open(os.path.join(rd, "config.yaml"))))
        except OSError as e:
            c = {"_error": repr(e)}
        diff = {k: [refc.get(k), c.get(k)] for k in set(c) | set(refc) if str(refc.get(k)) != str(c.get(k))}
        out[f"{name}|{h}|{t}|{os.path.basename(f)}"] = {k: r.get(k) for k in ("val_curve", "validate_every", "val_loss",
            "val_mse_curve", "train_eval_mse_curve", "best_step", "val_steps")} | {"run_dir": rd, "diff": diff}
print("CBSPILOT " + json.dumps(out))
'''


def collect():
    from analysis.common.readers import site_python
    args = [f"'sweep/sweep_config_cbs_pilot_b{b}.yaml#runs/cbs_b{b}/trial_HP'" for b in BATCHES]
    args += [f"'sweep/sweep_config_cbs_pilot_zng_{a}.yaml#{z_best(a)[2]}'" for a in ZSW]
    raw = site_python(REMOTE, args, "CBSPILOT")   # every pilot run is on CC (site pick, 2026-11-29)
    bad = {k: {d: v for d, v in r["diff"].items() if not ALLOWED.match(d)} for k, r in raw.items()}
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, f"config keys other than seed/batch/steps/paths differ from the reference run: {bad}"
    json.dump(raw, open(RAW, "w"))
    print(f"wrote {RAW}: {len(raw)} results; diff keys seen: {sorted({d for r in raw.values() for d in r['diff']})}")


VAL_RE = re.compile(r"^\[\S+ \S+ I\] Val loss \(combined\): \S+ \| val_loss_no_reg: (\S+)", re.M)   # scan_state's


def failed_logs():
    """The pretraining pilot runs that ended FAILED (registry) leave no result: each one's validation curve read from its
    log (scan_state's rule for scan trials without a result; on a clean run the log curve is the result's to 7 digits),
    where it diverged and how it ended -> data/pilot_failed.json"""
    import sqlite3
    db = sqlite3.connect(os.path.expanduser("~/.local/share/ccorch/runs.db"))
    failed = {r for (r,) in db.execute("select id from runs where state = 'FAILED' and note like 'cbs_pilot pre|%'")}
    out = {}
    for run, j in json.load(open(MANIFEST)).items():
        if run in failed and not j.get("smoke"):
            txt = subprocess.run(["site", "logs", run, "-n", "100000"], capture_output=True, text=True, timeout=600).stdout
            dv = re.search(r"non-finite-gradient steps \(patience \d+\) at step (\d+)", txt)
            err = re.search(r"\[run_trial\] Trial FAILED: (.*)", txt)
            out[run] = {"label": j["label"], "B": j["B"], "hp_idx": j["hp_idx"], "val_curve": [float(v) for v in VAL_RE.findall(txt)],
                        "validate_every": 85, "diverged_at": int(dv.group(1)) if dv else None, "error": err and err.group(1),
                        "n_nonfinite_steps": txt.count("Skipping update, non-finite gradient norm")}
            n, T = len(out[run]["val_curve"]), T_PRE[j["B"]]
            assert (dv and n * 85 <= int(dv.group(1)) < (n + 1) * 85) or n in (T // 85, T // 85 + 1), \
                f"{run}: log curve misaligned with its steps (a truncated log head?)"
    json.dump(out, open(os.path.join(HERE, "data", "pilot_failed.json"), "w"), indent=1)
    print(f"wrote pilot_failed.json: {len(out)} runs")


def pre_trials(raw):
    """cbs_read's input {B: [trial]}: the scan's seed-42 hp1333 trial (relabelled 421333) and the pilot's seeds; a run
    that left no result enters with its log curve (pilot_failed.json), as the scan's diverged trials do."""
    scan = json.load(open(os.path.join(HERE, "data", "cbs_trials.json")))
    tr = {str(b): [dict(t, hp_idx=420000 + int(t["hp_idx"])) for t in scan[str(b)] if int(t["hp_idx"]) in (1333, *HP3)]
          for b in BATCHES}
    for k, r in raw.items():
        name, h, t, _ = k.split("|")
        b = int(name.rsplit("_b", 1)[1]) if name.startswith("cbs_pilot_b") else None
        if b and int(t) == T_PRE[b]:
            lr = HP1333 if int(h) % 10000 == 1333 else HP3[int(h) % 10000][0]
            tr[str(b)].append({"hp_idx": int(h), "lr": lr["training.lr"], "val_curve": r["val_curve"],
                               "validate_every": r["validate_every"], "val_steps": r.get("val_steps")})
    fp = os.path.join(HERE, "data", "pilot_failed.json")
    for f in (json.load(open(fp)) if os.path.exists(fp) else {}).values():
        h, b = f["hp_idx"], str(f["B"])
        if r := [t for t in tr[b] if t["hp_idx"] == h]:
            a = r[0]["val_curve"]   # the log prints 7 digits and, after a full horizon, one closing validation more
            assert not a or (0 <= len(f["val_curve"]) - len(a) <= 1 and np.allclose(a, f["val_curve"][:len(a)], rtol=1e-5, atol=1e-6)), \
                f"{f['label']}: result and log disagree"
            continue
        lr = HP1333 if h % 10000 == 1333 else HP3[h % 10000][0]
        tr[b].append({"hp_idx": h, "lr": lr["training.lr"], "validate_every": f["validate_every"],
                      "val_curve": f["val_curve"][:T_PRE[int(b)] // f["validate_every"]],   # drop the closing validation (at T, not a multiple of 85)
                      "diverged_at": f["diverged_at"], "from_log": True})
    return tr


def zng_cells(raw):
    """{arm: {seed: {B: best val MSE(log|M|^2)}}}: each run's lowest validation (ft_bcrit's selection), in the target's
    units (x STD2, as ft_bcrit.cells50); seed 42 at 2048 from the search's own trial (ft_bcrit_ep50_raw.json)."""
    from ft_bcrit import STD2
    out = {a: {} for a in ZSW}
    for k, r in raw.items():
        name, h, t, _ = k.split("|")
        if name.startswith("cbs_pilot_zng_"):
            arm, s, b = name.rsplit("_", 1)[1], int(h) // 100000, int(h) % 100000
            if int(t) == 500000 // b:
                out[arm].setdefault(s, {})[b] = float(np.nanmin(r["val_mse_curve"])) * STD2
    ep = json.load(open(os.path.join(HERE, "data", "ft_bcrit_ep50_raw.json")))
    for arm in ZSW:
        best = min(np.nanmin(v["val_mse_curve"]) for k, v in ep.items() if k.startswith(f"{arm}|2048|"))
        out[arm].setdefault(42, {})[2048] = float(best) * STD2
    return out


def trial_hours():
    """{B: [GPU-hours of each scan trial, in search order]}: validations x its validate_every x its measured s/step
    (cbs_state.json, whose trial order is cbs_trials.json's)."""
    st = json.load(open(os.path.join(HERE, "data", "cbs_state.json")))
    tr = json.load(open(os.path.join(HERE, "data", "cbs_trials.json")))
    return {b: [len(t["log_curve"]) * u["validate_every"] * (t["sec_per_step"] or 0) / 3600
                for t, u in zip(v["trials"], tr[b])] for b, v in st.items()}


def cost():
    """GPU-hours. The tuned scan: per trial, steps run x its measured s/step (trial_hours: training steps only, no
    start-up). The pilot: per run, the registry's first-seen-running to finished (start-up included; the submission
    time where a run ended before it was seen running), per kind and batch."""
    import sqlite3
    scan = {b: sum(v) for b, v in trial_hours().items()}
    db = sqlite3.connect(os.path.expanduser("~/.local/share/ccorch/runs.db"))
    pil = {}
    for note, a, r, b in db.execute("select note, submitted, running_seen, finished from runs where note like 'cbs_pilot %' "
                                    "and note not like '%smoke' and state = 'COMPLETED'"):
        kind, arm, B = note.split()[1].split("|")[:3]
        pil.setdefault(f"{arm}|{B}", []).append((b - (r if r and r < b else a)) / 3600)
    r3 = lambda v: float(f"{v:.3g}")
    return {"scan_gpu_h_by_batch": {b: r3(v) for b, v in scan.items()}, "scan_gpu_h": r3(sum(scan.values())),
            "pilot_h_per_run": {k: r3(float(np.median(v))) for k, v in sorted(pil.items())},
            "pilot_runs": {k: len(v) for k, v in sorted(pil.items())}}


def best_fit(tr, bs, L):
    """B_crit from each batch's best trial among tr[b] (the trials offered), by cbs_read.read's rule: a batch whose best
    trial on S_B(-2.08) sits at the edge of its lr window (else this target's best) is left out of the fit; None with
    fewer than 2 batches."""
    from cbs_read import best_trial, fit_bcrit, lr_at_edge, lr_window, EDGE_TARGET
    pts = []
    for b in bs:
        S, t = best_trial(tr[b], L)
        e = best_trial(tr[b], EDGE_TARGET)[1] or t
        if S is not None and not lr_at_edge(e["lr"], lr_window(b)):
            pts.append((b, S))
    return fit_bcrit(*zip(*pts))[1] if len(pts) >= 2 else None


def truncated_bcrit(tr, bs, k, L):
    """B_crit from the first k trials of each batch in bs (best_fit)."""
    return best_fit({b: tr[str(b)][:k] for b in bs}, bs, L)


def truncated():
    """Candidate cheaper scans from existing data: B_crit from the first k trials of each batch's search on every subset
    of 3 or more batches, against the full scan (8 trials, 5 batches). k = 3 and 6 are whole DyHPO waves (3, 3, 2), so a
    k-trial search makes the same picks; other k would not. NESTED: each cell is a subset of the scan it is compared
    with, so its agreement is partly built in; this ranks candidates, a new seed tests them (step 7).
    -> data/cbs_truncated.json"""
    from itertools import combinations
    from cbs_read import TARGETS
    tr = json.load(open(os.path.join(HERE, "data", "cbs_trials.json")))   # each batch's trials in search order
    full = json.load(open(os.path.join(HERE, "data", "cbs_readout.json")))
    th = trial_hours()
    out = {"_note": "nested: every cell is a subset of the full scan it is compared with"}
    for nb in (5, 4, 3):
        for bs in combinations(BATCHES, nb):
            for k in (3, 6, 8):
                row = {}
                for L in TARGETS:
                    bc = truncated_bcrit(tr, bs, k, L)
                    lo, _, hi = full[str(L)]["B_crit_trial_q16_50_84"]
                    row[str(L)] = bc / full[str(L)]["B_crit"] if bc else None
                    row[f"{L}_in_trial_band"] = bool(bc and lo <= bc <= hi)
                row["gpu_h"] = sum(sum(th[str(b)][:k]) for b in bs)
                out[f"{'/'.join(map(str, bs))}|k{k}"] = row
    json.dump(out, open(os.path.join(HERE, "data", "cbs_truncated.json"), "w"), indent=1)
    ok = {key: r for key, r in out.items() if key[0] != "_" and all(r[str(L)] and 0.5 <= r[str(L)] <= 2 for L in TARGETS)}
    for key, r in sorted(ok.items(), key=lambda x: x[1]["gpu_h"])[:12]:
        print(key, {L: round(r[str(L)], 2) for L in TARGETS}, "in band", [r[f"{L}_in_trial_band"] for L in TARGETS], round(r["gpu_h"], 1))


def read():
    from cbs_read import fixed_hp, TARGETS
    raw = json.load(open(RAW))
    scan = json.load(open(os.path.join(HERE, "data", "cbs_readout.json")))
    pt = pre_trials(raw)
    f = {h: v for h, v in fixed_hp(pt).items() if int(h) % 10000 == 1333}
    pre = {}
    for L in TARGETS:
        ref = scan[str(L)]["B_crit"]
        bc = {h: f[h][str(L)]["B_crit"] for h in f}
        ok = [v for v in bc.values() if v]
        pre[str(L)] = {"scan_B_crit": ref, "B_crit_by_seed": {str(int(h) // 10000): v for h, v in bc.items()},
                       "ratio_by_seed": {str(int(h) // 10000): (v / ref if v else None) for h, v in bc.items()},
                       "S_by_seed": {str(int(h) // 10000): f[h][str(L)]["S"] for h in f},
                       "seed_spread": max(ok) / min(ok) if len(ok) > 1 else None,
                       "within_bar": sum(1 for v in ok if 1 / BAR_BCRIT <= v / ref <= BAR_BCRIT), "n_seeds": len(bc)}
    z = zng_cells(raw)
    tuned = json.load(open(os.path.join(HERE, "data", "ft_bcrit_ep50.json")))["arms"]
    zng = {}
    for arm, by in z.items():
        r = {str(s): by[s][2048] / by[s][128] for s in sorted(by) if 2048 in by[s] and 128 in by[s]}
        zng[arm] = {"best_by_seed": {str(s): {str(b): v for b, v in sorted(by[s].items())} for s in sorted(by)},
                    "argmin_batch_by_seed": {str(s): min(by[s], key=by[s].get) for s in sorted(by)},
                    "r_2048_over_128_by_seed": r, "tuned_r50": tuned[arm]["r50"],
                    "small_wins": sum(1 for v in r.values() if v > BAR_R), "n_seeds": len(r)}
    res = {"pretrain": pre, "zng": zng, "cost": cost(), "pretrain3": read3(pt, scan)}
    fp = os.path.join(HERE, "data", "pilot_failed.json")   # the blown-up runs: the guard's step (None: ran to its horizon), steps skipped
    res["failed"] = {f["label"]: {k: f[k] for k in ("diverged_at", "n_nonfinite_steps")}
                     for f in (json.load(open(fp)) if os.path.exists(fp) else {}).values()}
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res))   # one line: verify_claims reads the last JSON line


def read3(pt, scan):
    """Step 7: per seed, at each batch the best of the 3 initial-design sets (S_B(L) = their min), B_crit fitted on every
    batch subset of 3 or more; ratio to the scan per target, seed spread; seeds whose 3 sets are not all in, skipped."""
    from itertools import combinations
    from cbs_read import TARGETS
    sets = (1333, *HP3)
    out = {}
    for nb in (5, 4, 3):
        for bs in combinations(BATCHES, nb):
            row = {}
            for L in TARGETS:
                ref, bc = scan[str(L)]["B_crit"], {}
                for s in (42, *SEEDS_PRE):
                    by = {b: {t["hp_idx"]: t for t in pt[str(b)]} for b in bs}
                    if not all(s * 10000 + h in by[b] for b in bs for h in sets):
                        continue
                    v = best_fit({b: [by[b][s * 10000 + h] for h in sets] for b in bs}, bs, L)
                    bc[str(s)] = v / ref if v else None
                ok = [v for v in bc.values() if v]
                row[str(L)] = {"ratio_by_seed": bc, "seed_spread": max(ok) / min(ok) if len(ok) > 1 else None}
            out["/".join(map(str, bs))] = row
    pb = out["_per_batch"] = per_batch3(pt)
    tr = json.load(open(os.path.join(HERE, "data", "cbs_trials.json")))   # the tuned scan on the same pricing as the sets
    out["_scan_gpu_h_v100_est"] = sum(min(len(t["val_curve"]) * t["validate_every"], T_PRE[int(b)]) * V100_S_PER_STEP[int(b)] / 3600
                                      for b, v in tr.items() for t in v)
    for key, row in out.items():   # each subset's GPU-h per seed: as run, and under the stop rule
        if key[0] != "_":
            for c in ("gpu_h_as_run", "gpu_h_stop_rule"):
                row[c] = {str(s): sum(pb[f"{s}|{b}"][c] for b in key.split("/")) for s in (42, *SEEDS_PRE)}
    return out


V100_S_PER_STEP = {2048: 0.654, 4096: 0.719, 8192: 0.820, 16384: 1.019, 32768: 1.89}   # the scan's medians (design 2026-11-29)


def per_batch3(pt):
    """Per seed and batch: each set's steps to every target, where its curve ends (validations x 85: its horizon, the
    -2.30 stop or its blow-up), the winning set per target, and the GPU-h (steps x V100 s/step, an estimate: training
    steps only) as run and under the stop rule (each set cut at the first -2.30 crossing among the 3 sets of its seed
    and batch, rounded up to that validation)."""
    from cbs_read import TARGETS
    from run_trial import steps_to_target
    out = {}
    for s in (42, *SEEDS_PRE):
        for b in BATCHES:
            ts = {t["hp_idx"] % 10000: t for t in pt[str(b)] if t["hp_idx"] // 10000 == s}
            if len(ts) < 3:
                continue
            S = {h: {str(L): steps_to_target(t, L) for L in TARGETS} for h, t in ts.items()}
            ran = {h: min(len(t["val_curve"]) * t["validate_every"], T_PRE[b]) for h, t in ts.items()}
            x = [v[str(TARGETS[-1])] for v in S.values() if v[str(TARGETS[-1])] is not None]
            cut = int(np.ceil(min(x) / 85) * 85) if x else None
            stop = {h: min(r, cut) if cut else r for h, r in ran.items()}
            out[f"{s}|{b}"] = {"S": S, "steps_run": ran, "diverged_at": {h: t.get("diverged_at") for h, t in ts.items()},
                               "winner": {str(L): min((h for h in S if S[h][str(L)] is not None), key=lambda h: S[h][str(L)], default=None)
                                          for L in TARGETS},
                               "gpu_h_as_run": sum(ran.values()) * V100_S_PER_STEP[b] / 3600,
                               "gpu_h_stop_rule": sum(stop.values()) * V100_S_PER_STEP[b] / 3600}
    return out


def plot_zng():
    """Per arm: each seed's best validation MSE against batch (one run per batch at the arm's batch-2048-tuned hp),
    beside the tuned D563 bests at 128 and 2048 (each batch's own 16-19-trial search)."""
    import plot_style as ps
    z = zng_cells(json.load(open(RAW)))
    tuned = json.load(open(os.path.join(HERE, "data", "ft_bcrit_ep50.json")))["cells"]
    fig, axs = ps.figure(ncols=1, nrows=3); axs = list(axs.flat) if hasattr(axs, "flat") else list(axs)
    cols = {42: ps.C.blue, 43: ps.C.vermillion, 44: ps.C.green}
    panels = (("muon", "Muon optimiser", axs[0]), ("adam", "Adam optimiser", axs[1]), ("Fn", "fine-tuned from pretraining", axs[2]))
    for arm, name, ax in panels:
        ax.set_title(name)
        for s in sorted(z[arm]):
            b = sorted(z[arm][s])
            ax.plot(b, [z[arm][s][x] for x in b], "o-", color=cols[s], label=f"seed {s}, tuned at $B=2048$")
        ax.plot([128, 2048], [tuned[f"{arm}|128"]["val_best"], tuned[f"{arm}|2048"]["val_best"]], "k*", ms=9, ls="none",
                label="tuned at each $B$")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel(r"batch size $B$")
        ax.set_ylabel(r"best MSE$(\log|\mathcal{M}|^2)$")
        ps.process_label(ax, r"$q\bar q\to Z+4g$")   # the arm is named by panel position in the caption
    ps.legend(axs[2], "lower right", fontsize=8)
    ps.save(fig, os.path.join(HERE, "figs", "pilot_zng"))


def plot_pre(three=False):
    """Per target: steps to the target against batch for each seed with its fit S_min(1+B_crit/B), beside the tuned scan
    (each batch's best of 8 trials) and its fit. Step 6 (pilot_pre): one run per batch at hp1333. Step 7 (three,
    pilot_pre3): at each batch the best of the 3 initial-design sets, the drawn fit asserted equal to read3's."""
    import plot_style as ps
    from cbs_read import fit_bcrit, TARGETS
    rd = json.load(open(OUT))
    scan = json.load(open(os.path.join(HERE, "data", "cbs_readout.json")))
    if three:
        pb = rd["pretrain3"]["_per_batch"]
        S_by = {str(L): {s: {str(b): min((v[str(L)] for v in pb[f"{s}|{b}"]["S"].values() if v[str(L)] is not None),
                                         default=None) for b in BATCHES} for s in ("42", "43", "44")} for L in TARGETS}
    else:
        S_by = {str(L): rd["pretrain"][str(L)]["S_by_seed"] for L in TARGETS}
    fig, axs = ps.figure(ncols=1, nrows=3); axs = list(axs.flat) if hasattr(axs, "flat") else list(axs)
    cols = {"42": ps.C.blue, "43": ps.C.vermillion, "44": ps.C.green}
    panels = list(zip(TARGETS, (axs[0], axs[1], axs[2])))
    x = np.geomspace(BATCHES[0], BATCHES[-1], 100)
    for L, ax in panels:
        for s, S in S_by[str(L)].items():
            pts = [(int(b), v) for b, v in S.items() if v is not None]
            ax.plot(*zip(*pts), "o", color=cols[s], label=f"seed {s} (best of 3 sets)" if three else f"seed {s} (set 1)")
            smin, bc = fit_bcrit(*zip(*pts))
            if three:   # the drawn fit is the read's
                want = rd["pretrain3"]["/".join(map(str, BATCHES))][str(L)]["ratio_by_seed"][s] * scan[str(L)]["B_crit"]
                assert abs(bc / want - 1) < 1e-6, (L, s, bc, want)
            ax.plot(x, smin * (1 + bc / x), "-", color=cols[s])
        r = scan[str(L)]
        pts = [(b["B"], b["S"]) for b in r["batches"] if b.get("lr_edge") is False]
        ax.plot(*zip(*pts), "k*", ms=9, label="tuned at each $B$ (scan)")
        ax.plot(x, r["S_min"] * (1 + r["B_crit"] / x), "k--")
        ax.plot([], [], "-", color=ps.C.grey, label=r"fit $S_{\min}(1+B_{\rm crit}/B)$")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xticks(BATCHES, [rf"$2^{{{int(np.log2(b))}}}$" for b in BATCHES])
        ax.xaxis.set_minor_formatter(__import__("matplotlib").ticker.NullFormatter())
        ax.set_xlabel(r"batch size $B$")
        ax.set_ylabel(r"steps $S$ to $\mathcal{L}_{\rm val}\leq$" + f"{L:g}")
    ps.legend(panels[0][1], "upper right", fontsize=8)
    ps.save(fig, os.path.join(HERE, "figs", "pilot_pre3" if three else "pilot_pre"))


def selfcheck():
    """Labels decode to seed and batch; the smoke jobs differ from the design's only in t_steps and time."""
    js = jobs()
    assert len(js) == 10 + 20 + 3 * 14, len(js)
    assert len({(j["config"], j["hp_idx"]) for j in js}) == len(js)   # one run dir and result name per run
    assert all((j["hp_idx"] // 10000, j["hp_idx"] % 10000) == (j["seed"], int(j.get("arm", "hp1333")[2:]))
               for j in js if j["kind"] == "pre")
    assert all((j["hp_idx"] // 100000, j["hp_idx"] % 100000) == (j["seed"], j["B"]) for j in js if j["kind"] == "zng")
    for s in jobs(smoke=True):
        d = next(j for j in js if j["config"] == s["config"] and j["hp_idx"] == s["hp_idx"] - SMOKE)
        assert {k for k in s if s[k] != d.get(k)} == {"hp_idx", "t_steps", "time", "smoke"}, s
    from cbs_read import TARGETS
    tr, full = (json.load(open(os.path.join(HERE, "data", f))) for f in ("cbs_trials.json", "cbs_readout.json"))
    assert all(abs(truncated_bcrit(tr, BATCHES, 8, L) / full[str(L)]["B_crit"] - 1) < 1e-6 for L in TARGETS)
    man = {str(i): {"label": label(j)} for i, j in enumerate(js)}   # a manifest with every design run: nothing left
    assert not [j for j in js if label(j) not in {v["label"] for v in man.values()}]
    assert len({label(j) for j in js}) == len(js)
    assert ALLOWED.match("seed") and ALLOWED.match("training.batchsize") and not ALLOWED.match("training.lr")
    print("selfcheck OK")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "submit":
        only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
        submit(sys.argv[2], "--smoke" in sys.argv, only)
    else:
        {"collect": collect, "failed_logs": failed_logs, "read": read, "plot_zng": plot_zng, "plot_pre": plot_pre, "plot_pre3": lambda: plot_pre(True), "truncated": truncated, "selfcheck": selfcheck}[cmd]()
