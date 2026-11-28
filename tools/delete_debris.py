#!/usr/bin/env python3
"""Delete our own cheap-to-rebuild debris on a site (D550, cc_disk, 2026-11-25: "and yes, delete the debris."), as a
CPU job (scripts/job_delete_debris.sh), never on a login node. Classes, each re-checked here at run time:
  smoke    the named old smoke, test and probe outputs under $SCRATCH (NAMED below: none cited in the repo, 2026-11-24)
  mmap     amp_mmap_cache keys in MMAP format 2 (current code reads only data_mmap.MMAP_VERSION), kept if any live
           slurm job of the user names the key in its stdout (cache_guard.site_users)
  scratch  the scratch run dirs the probe tools left in $SCRATCH (tempfile.mkdtemp prefixes below), older than --scratch-days
  smoke_models  the model files (WEIGHTS, anything under models/) of the launch-path smoke runs in runs/zz_smoke/
           (scripts/job_config_smoke.sh, 50 steps) with no file newer than --scratch-days and whose name no committed
           file names; their configs, logs and metrics stay (D550's "old smoke and probe runs")
  preds    the per-event zero-shot prediction dirs scripts/job_catalog_v3_short.sh writes ($SCRATCH/zz_v4_short_*,
           zz_v4_long_*, with their .prev_* copies) with no file newer than --pred-days, kept when a pending step of an open
           plan entry (next/asks of one not done or withdrawn; D606) or a live slurm job of the user (scontrol record or stdout) names the
           dir or its arm (D605, 2026-11-28: "Then of course delete them, why would they even be there in the first
           place?"); run after every prune pass by scripts/prune_site.sh so they never pile up again
  run_outs the final-model per-event predictions (preds_<split>.npz) and per-event plots (plots_N/histograms,
           delta*) in run dirs under runs/, runs_from_lxplus/, runs_from_jeanzay/ that run.py (train=false) remakes from
           the run's kept model, in families no tracked file, pending step or live job names (D606, 2026-11-28: "Yes of
           course, do the re scan"); run_outs() lists what keeps each family
Scheduler logs (*.out in the checkout root) are never deleted here: committed analyses parse them (ws_objective_check.py,
cited as % src: in docs/results.tex; size_figs.py), so they are evidence, not debris (design review 2026-11-25).
A class whose listed total exceeds 2x its expected size (--expect-gib) is skipped and reported. Writes the manifest (class, apparent bytes, path) to --manifest before deleting anything, then deletes and prints the
apparent GiB per class. --dry-run lists only.
    python tools/delete_debris.py --manifest $SCRATCH/zz_cc_disk/deleted.tsv [--dry-run]
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
NAMED = ["zz_v3_smoke_Q_62382593", "zz_v3_smoke_Q_62382608", "zz_v3_smoke_baseline_more_signed_62412176",
         "zz_v3_smoke_baseline_sign_near_62411994", "zz_v3_smoke_baseline_sign_pairs_62411993",
         "zz_v3_smoke_baseline_sign_pairs_bounded_62441776", "zz_v3_smoke_dimensionless_muon_62411859",
         "zz_v3_smoke_v4_dimensionless_muon_62461424", "zz_v3_smoke_v4_dimensionless_muon_62464686",
         "zz_v3_smoke_v4_dimensionless_muon_pp_62884376", "zz_v3_smoke_v4_dimensionless_muon_pp_62889334",
         "zz_v3_smoke_v4_het_control_62899632", "zz_v3_smoke_v4_het_default25_63533679",
         "zz_v3_smoke_v4_het_default25_63533681", "zz_lowd_smoke", "zz_memmap_test", "zz_memmap_test_dimless",
         "zz_memmap_test_dimless_inmem_prev.npz", "zz_memmap_test_v3.log", "zz_probe_long_w16_62929016",
         "zz_probe_long_w16_62932850", "zz_probe_long_w32_62932851", "zz_probe_long_w8_62929015",
         "zz_probe_long_w8_62932622"]
NAMED += [n + ".recipe.yaml" for n in NAMED if n.startswith("zz_v3_smoke_")]
WEIGHTS = (".pt", ".pt.gz", ".ckpt", ".pth")
PRED_PREFIXES = ("zz_v4_short_", "zz_v4_long_")
SCRATCH_PREFIXES = ("zeroshot_", "signed_ab_", "kshot_", "rebuild_", "f24net_run_", "kitprec_", "evalbest_")


def apparent(p):
    if not os.path.isdir(p) or os.path.islink(p):
        return os.lstat(p).st_size
    t = 0
    for d, dns, fns in os.walk(p):
        for f in fns:
            try:
                t += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
    return t


def newest(p):
    try:
        return max([os.lstat(p).st_mtime] + [os.lstat(os.path.join(d, f)).st_mtime for d, _, fs in os.walk(p) for f in fs])
    except OSError:            # a file vanished mid-walk: something is changing the dir now (2026-11-28, ccj_a88b95e2bac7)
        return time.time()


def live_text():
    """the scontrol records and stdout contents of the user's live slurm jobs, joined; None when squeue is unreadable"""
    try:
        r = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"], capture_output=True,
                           text=True, timeout=60)
    except Exception:
        return None
    if r.returncode:
        return None
    out = []
    for j in r.stdout.split():
        try:
            r = subprocess.run(["scontrol", "show", "job", "-o", j], capture_output=True, text=True, timeout=60)
        except Exception:
            return None
        if r.returncode:       # a job that ended since squeue leaves no record and names no dir
            continue
        info = r.stdout
        out.append(info)
        m = re.search(r"StdOut=(\S+)", info)
        try:
            out.append(open(m.group(1).replace("%j", j), errors="replace").read()) if m else None
        except OSError:
            pass
    return "\n".join(out)


def pending_words(plan):
    """the words of the pending steps (next, asks) of every plan entry not done or withdrawn"""
    import yaml
    # D606 (2026-11-28): an entry reads an output only through work still to do, so only the pending steps of a
    # not-done entry count (its history and designs name arms whose runs it used, not a read to come)
    texts = [yaml.safe_dump([e.get("next"), e.get("asks"), e.get("ask")]) for e in yaml.safe_load(open(plan))["entries"]
             if e.get("status") not in ("done", "withdrawn")]
    return set(re.findall(r"[A-Za-z0-9_.*-]+", "\n".join(texts)))


RUN_OUTS = re.compile(r"(preds_(train|val|test)\.npz|plots_\d+/(histograms|delta|delta_prepd|delta_abs)\.pdf)$")


def run_outs(roots, days, plan):
    """(path, None) for each run output to delete, (family, why) once per kept family: a final-model evaluation's
    per-event predictions (preds_<split>.npz, evaluation.save_predictions; sigma_stage/ of a HETEROSC run) and its
    per-event plots (histograms, delta*), which run.py with train=false remakes from the run's models/; kept per family
    (runs/<family>) when a tracked file outside plan/ (an analysis, tool, job script, docs/results.tex) names it, a
    pending step or a live job names it or its run, the run holds no model file, or a file of the run is newer than days"""
    g = subprocess.run(["git", "-C", ROOT, "grep", "-h", "-o", "-I", "-E", r"[A-Za-z0-9_.-]{3,}", "--", ".",
                        ":!plan/", ":!tools/delete_debris.py", ":!tests/test_delete_debris.py"],
                       capture_output=True, text=True)
    assert g.returncode in (0, 1), "git grep failed (%d): no family can be shown unnamed" % g.returncode
    code = set(g.stdout.split())
    words, live = pending_words(plan), live_text()
    now = time.time()
    for root in roots:
        if not os.path.isdir(root):
            continue
        for fam in sorted(os.listdir(root)):
            top = os.path.join(root, fam)
            if not os.path.isdir(top) or os.path.islink(top):
                continue
            why = ("squeue unreadable" if live is None else "named by a live job" if fam in live
                   else "named in the repo" if fam in code else "named by an open entry's pending step" if fam in words
                   else None)
            if why:
                yield top, why
                continue
            runs = {}                      # run dir (holds config.yaml) -> its outputs
            for d, ds, fs in os.walk(top):
                ds[:] = [x for x in ds if x != "models"]
                for f in fs:
                    q = os.path.join(d, f)
                    if RUN_OUTS.search(q):
                        r = d
                        while r != top and not os.path.isdir(os.path.join(r, "models")):
                            r = os.path.dirname(r)
                        runs.setdefault(r, []).append(q)
            for r, fs in sorted(runs.items()):
                name = os.path.basename(r)
                m = os.path.join(r, "models")
                if not os.path.isdir(m) or not any(x.endswith(WEIGHTS) for x in os.listdir(m)):
                    yield r, "no model file to remake them from"
                elif name in live or name in words:
                    yield r, "run named by a live job or a pending step"
                elif now - newest(r) <= days * 86400:
                    yield r, "written within %g days" % days
                else:
                    for q in fs:
                        yield q, None


def pred_dirs(scratch, pred_days, plan):
    """(path, None) for each prediction dir to delete, (path, why) for each kept one"""
    import fnmatch
    words = pending_words(plan)
    # a glob naming the whole class (zz_v4_*, zz_v4_short_*, written by this entry's own record) names no reader
    globs = [w for w in words if "*" in w and len(w.replace("*", "")) >= 6
             and not (w.split("*")[0] and any(x.startswith(w.split("*")[0]) for x in PRED_PREFIXES))]
    live = live_text()
    now = time.time()
    with os.scandir(scratch) as it:
        for e in sorted(it, key=lambda e: e.name):
            if not e.name.startswith(PRED_PREFIXES) or not e.is_dir(follow_symlinks=False):
                continue
            arm = e.name.split("_", 3)[3]          # zz_v4_short_<arm>, zz_v4_long_<arm...>
            base = re.sub(r"_seed\d+$", "", arm)   # a step naming an arm's pair (seeds 42, 43) names its _seed2 dir too
            if live is None:
                yield e.path, "squeue unreadable"
            elif e.name in live or arm in live:
                yield e.path, "named by a live job"
            elif {e.name, arm, base} & words or any(fnmatch.fnmatch(n, g) for n in (e.name, arm) for g in globs):
                yield e.path, "named by an open entry's pending step"
            elif now - newest(e.path) <= pred_days * 86400:
                yield e.path, "written within %g days" % pred_days
            else:
                yield e.path, None


def candidates(scratch, scratch_days, classes=(), pred_days=7.0, plan=None):
    from data_mmap import MMAP_VERSION
    from cache_guard import site_users
    now = time.time()
    for n in NAMED:
        p = os.path.join(scratch, n)
        if os.path.lexists(p):
            yield "smoke", p
    for k in glob.glob(os.path.join(scratch, "amp_mmap_cache", "*", "meta.json")):
        key = os.path.basename(os.path.dirname(k))
        d = json.load(open(k))
        fmt = d.get("key_doc", d).get("version")
        if fmt == 2 and MMAP_VERSION > 2 and not site_users(key):
            yield "mmap", os.path.dirname(k)
    with os.scandir(scratch) as it:
        for e in it:
            if e.name.startswith(SCRATCH_PREFIXES) and now - e.stat(follow_symlinks=False).st_mtime > scratch_days * 86400:
                yield "scratch", e.path
    smokes = os.path.join(os.environ["PROJECT_DIR"], "runs", "zz_smoke")
    g = subprocess.run(["git", "-C", ROOT, "grep", "-h", "-o", "zz_smoke_[A-Za-z0-9_.-]*"], capture_output=True, text=True)
    assert g.returncode in (0, 1), "git grep failed (%d): no smoke run can be shown unnamed" % g.returncode
    named = g.stdout.split()
    for r in sorted(glob.glob(os.path.join(smokes, "*/"))):
        r = r.rstrip("/")
        files = [os.path.join(d, f) for d, _, fs in os.walk(r) for f in fs]
        if os.path.basename(r) in named or any(now - os.lstat(f).st_mtime <= scratch_days * 86400 for f in files):
            continue
        for f in files:
            if f.endswith(WEIGHTS) or "/models/" in f[len(r):]:
                yield "smoke_models", f
    if "run_outs" in classes:
        roots = [os.path.join(os.environ["PROJECT_DIR"], x) for x in ("runs", "runs_from_lxplus", "runs_from_jeanzay")]
        for p, why in run_outs(roots, pred_days, plan):
            if why:
                print("KEPT run_outs %s: %s" % (os.path.relpath(p, os.environ["PROJECT_DIR"]), why))
            else:
                yield "run_outs", p
    if "preds" in classes:
        for p, why in pred_dirs(scratch, pred_days, plan):
            if why:
                print("KEPT preds %s: %s" % (os.path.basename(p), why))
            else:
                yield "preds", p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--scratch-days", type=float, default=3.0)
    ap.add_argument("--classes", default="smoke,mmap,scratch,smoke_models")
    ap.add_argument("--pred-days", type=float, default=7.0, help="preds: kept while any file is newer")
    ap.add_argument("--plan", default=os.path.join(ROOT, "plan", "plan.yaml"))
    ap.add_argument("--expect-gib", default="smoke=1.4,mmap=4.8,scratch=2.2,smoke_models=7.0,preds=27.6,run_outs=30.0",
                    help="the inventory's apparent GiB per class (FA-ccin2p3-b949c4ee); a class listing over 2x is skipped")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    scratch = os.environ["SCRATCH"]
    import fcntl              # one pass at a time: the prune pass and a manual job raced on 2026-11-28 (ccj_a88b95e2bac7)
    os.makedirs(os.path.join(scratch, "zz_cc_disk"), exist_ok=True)
    lock = open(os.path.join(scratch, "zz_cc_disk", "delete_debris.lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    keep = set(a.classes.split(","))
    rows = [(c, apparent(p), p) for c, p in candidates(scratch, a.scratch_days, keep, a.pred_days, a.plan) if c in keep]
    for c, _, p in rows:      # a direct child of SCRATCH or of its mmap cache root; a smoke model file under runs/zz_smoke/
        if c == "smoke_models":
            assert p.startswith(os.path.join(os.environ["PROJECT_DIR"], "runs", "zz_smoke") + "/") and os.path.isfile(p), p
        elif c == "run_outs":
            assert os.path.isfile(p) and not os.path.islink(p) and RUN_OUTS.search(p) and "/models/" not in p, p
        else:
            assert os.path.dirname(p) in (scratch, os.path.join(scratch, "amp_mmap_cache")), p
    expect = {k: float(v) for k, v in (x.split("=") for x in a.expect_gib.split(","))}
    listed = {}
    for c, b, _ in rows:
        listed[c] = listed.get(c, 0) + b
    over = {c for c, b in listed.items() if b / 2 ** 30 > 2 * expect.get(c, 0)}
    for c in sorted(over):       # the 2x margin rule: a class far above what was approved is a finding, not deleted
        print("SKIPPED %s: listed %.2f GiB, over 2x the expected %.2f" % (c, listed[c] / 2 ** 30, expect.get(c, 0)))
    rows = [r for r in rows if r[0] not in over]
    if rows:                    # a recurring pass that finds nothing leaves no empty manifest
        with open(a.manifest, "w") as f:
            for r in rows:
                f.write("%s\t%d\t%s\n" % r)
    tot = {}
    for c, b, p in rows:
        if not a.dry_run:
            (shutil.rmtree if os.path.isdir(p) and not os.path.islink(p) else os.remove)(p)
        n, s = tot.get(c, (0, 0))
        tot[c] = (n + 1, s + b)
    for c, (n, s) in sorted(tot.items()):
        print("%s %s: %d entries, %.2f GiB apparent" % ("listed" if a.dry_run else "deleted", c, n, s / 2 ** 30))
    print("DEBRIS_DONE")


if __name__ == "__main__":
    main()
