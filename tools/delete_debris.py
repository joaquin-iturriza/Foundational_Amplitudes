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
  mmap_shifted  amp_mmap_cache keys holding one-loop pools stored with the mass-scheme shift, as tools/unshift_pools.py
           inventory listed them ($SCRATCH/zz_unshift/inventory.json "caches"): no recipe resolves to them once the
           corrected pools carry their new recipe_id (plan ladder_data_check), kept if a live slurm job names the key
  preds    the per-event zero-shot prediction dirs scripts/job_catalog_v3_short.sh writes ($SCRATCH/zz_v4_short_*,
           zz_v4_long_*, with their .prev_* copies) with no file newer than --pred-days, kept when a not-done study's section, or
           its frozen plan entry (any field but findings, history, evidence, dead_ends: D606), or a live slurm job of the user (scontrol record or stdout) names the
           dir or its arm (D605, 2026-11-28: "Then of course delete them, why would they even be there in the first
           place?"); run after every prune pass by scripts/prune_site.sh so they never pile up again
  listed   the run dirs (runs/kit/<run>) or their per-event prediction subdirs (runs/kit/<run>/preds) named one per line
           in a committed --list file (an entry's superseded runs, a scorer's npz once collected), kept if a live slurm
           job of the user names the run; only with --classes listed. A line zz_v4_short_<arm> / zz_v4_long_<arm> names
           that $SCRATCH prediction dir (one a reads check found no open step reading), kept unless its run
           runs/catalog_v4_<short|long>/<arm> keeps a model to remake it from (zero_shot_parent.py)
  catft    the three superseded fine-tune dirs $SCRATCH/zz_catft_{sep,emafix,refit_emafix} (D676, 2026-12-01: "Yes, it's fine
           to delete those"; their curves are in analysis/catalog_v3/data/catft_curves.json), kept if a live job names them
  lxplus_copy  $PROJECT_DIR/runs_from_lxplus once copied back to lxplus (D676): only while $SCRATCH/zz_cc_disk/
           runs_from_lxplus.verified holds "<files> <bytes>" of the copy as checked on lxplus, equal to what is on disk now
  mmap_listed  the amp_mmap_cache keys named one per line in --list (D676: keys the cache_readers.py census shows no
           reader of), or one feature set inside a key (<key>/<caps>/feat_<hash>), kept if a live slurm job names the key (cache_guard.site_users); only with --classes mmap_listed
  run_preds  stored per-event model predictions in every run dir under $PROJECT_DIR/runs, runs_from_lxplus and the
           sweep dirs ($RESULTS_DIR, $SWEEP_DIR) (D678, 2026-12-01: "Then of course delete the model predictions, why woukd
           they be there??"; D149's keep superseded for them): preds_<split>.npz and sigma_<split>.npz (experiment.py
           save_predictions, eval_delta.py), every .npy/.npz/.h5/.gz under a preds/ dir (base_experiment.py
           _save_preds_intermediate, kit preds), kit_benchmark/predictions.h5 and sigma_ln.npy (kit_predict.py). Kept: a file
           whose run dir a live job names (slurm or HTCondor) or a committed reader of open work matches (D712: a run only
           named by open work is deleted; KEPT counted per reader), a file written within a day; a file that is also an input
           (a pool: 'pool' in its name) is listed, never deleted; models, configs, metrics (kit_result.*) and logs never
           match. Only with --classes run_preds; KEPT/INPUT lines are counted, not printed one by one.
  mg_listed  MadGraph outputs <name>_standalone / <name>_events directly under the MadGraph work dir (MG5_WORK_DIR),
           named one per line in a committed --list file: outputs our tools made by mistake (audit_pools' gg->ZH loop
           build, catalog_case 2026-12-02); only with --classes mg_listed
  link_listed  stage model links runs/<run>/<stage>/models -> ../models named one per line in --list, made by hand on a
           copied run (fg_preproc, Jean Zay 2026-12-14); the link alone is removed, never its target (base_experiment
           _torch_load reads <run>/models without it); only with --classes link_listed
Scheduler logs (*.out in the checkout root) are never deleted here: committed analyses parse them (ws_objective_check.py,
cited as % src: in docs/results.tex; size_figs.py), so they are evidence, not debris (design review 2026-11-25).
preds and run_preds read the study words of this checkout's STUDIES.md, plus the words the laptop's has beyond it
(CCORCH_HOLDS' extra, for a checkout at the site commit `site` read): when it is neither the laptop's committed one nor
that commit's, they delete nothing and print SKIPPED (scripts/prune_site.sh then exits 1: a MAINTAIN event).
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
CATFT = ["zz_catft_sep", "zz_catft_emafix", "zz_catft_refit_emafix"]
RUN_PRED_RE = re.compile(r"/(preds|sigma)_(train|val|test)\.npz$|/preds/[^/]+\.(npy|npz|h5|gz)$"
                         r"|/kit_benchmark/(predictions\.h5|sigma_ln\.npy)$")
KEPT_ROWS = []   # run_preds' exclusions, written beside the manifest (<manifest>.kept.tsv)
STAGES = ("preds", "kit_benchmark", "sigma_stage")   # subdirs a run writes predictions into
# names too generic to say which run an entry reads: the stage subdirs and the dirs that hold many runs' families
CONTAINERS = set(STAGES) | {"models", "plots", "kit", "runs", "sweeps", "runs_from_lxplus"}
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


def files_of(p):
    return [os.path.join(d, f) for d, _, fs in os.walk(p) for f in fs]


def newest(p):
    try:
        return max([os.lstat(p).st_mtime] + [os.lstat(os.path.join(d, f)).st_mtime for d, _, fs in os.walk(p) for f in fs])
    except OSError:            # a file vanished mid-walk: something is changing the dir now (2026-11-28, ccj_a88b95e2bac7)
        return time.time()


def condor_q():
    """condor_q of the user's jobs (ClusterId Iwd Out Cmd Args per line), None when no query answers. Inside a condor
    worker job the local schedd is not the one that holds our jobs, so the job ad's schedd (GlobalJobId) is asked
    first, then every schedd (-global)."""
    user, args = os.environ.get("USER", ""), ["-nobatch", "-af", "ClusterId", "Iwd", "Out", "Cmd", "Args"]
    tries, ad = [[]], os.environ.get("_CONDOR_JOB_AD")
    if ad:
        try:
            m = re.search(r'^GlobalJobId\s*=\s*"([^#"]+)#', open(ad).read(), re.M)
        except OSError:
            m = None
        tries = ([["-name", m.group(1)]] if m else []) + [["-global"]]
    for t in tries:
        try:
            r = subprocess.run(["condor_q", *t, *([user] if user else []), *args], capture_output=True, text=True,
                               timeout=60)
        except Exception as e:
            print(f"condor_q {' '.join(t)}: {e}", file=sys.stderr)
            continue
        if r.returncode == 0:
            print(f"queue read: condor_q {' '.join(t)}", file=sys.stderr)
            return r
        print(f"condor_q {' '.join(t)}: rc {r.returncode}: {r.stderr.strip()[-300:]}", file=sys.stderr)
    return None


def live_text():
    """the scontrol records and stdout contents of the user's live slurm jobs (on HTCondor: condor_q's ad fields and
    stdout), joined; None when the queue is unreadable"""
    if shutil.which("squeue") is None and (shutil.which("condor_q") or os.environ.get("_CONDOR_JOB_AD")):  # lxplus
        r = condor_q()
        if r is None:
            return None
        out = [r.stdout]
        for ln in r.stdout.splitlines():
            _, iwd, o = (ln.split() + ["", ""])[:3]
            try:
                out.append(open(os.path.join(iwd, o), errors="replace").read()) if o else None
            except OSError:
                pass
        return "\n".join(out)
    try:
        r = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"], capture_output=True,
                           text=True, timeout=60)
    except Exception:
        return None
    if r.returncode:
        return None
    out = []
    ids = r.stdout.split()
    recs = {}
    if len(ids) > 50:   # one scontrol call for a long queue: one per job took past the CPU job's limit (~4000 jobs, 2026-12-09)
        try:
            r = subprocess.run(["scontrol", "show", "job", "-o"], capture_output=True, text=True, timeout=300)
        except Exception:
            return None
        if r.returncode:
            return None
        recs = {m.group(1): ln for ln in r.stdout.splitlines() for m in [re.match(r"JobId=(\S+)", ln)] if m}
    for j in ids:
        if recs:
            if j not in recs:  # ended since squeue
                continue
            info = recs[j]
        else:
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


def pred_dirs(scratch, pred_days, plan):
    """(path, None) for each prediction dir to delete, (path, why) for each kept one"""
    import fnmatch
    # D606 (2026-11-28): a study reads a prediction dir only through work still to do: not-done sections whole, and a
    # frozen plan entry (whose section is not done) but for its past-only fields (sweep/prune.py open_words)
    words = set().union(*open_entry_words(plan).values())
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
                yield e.path, "named by an open study's open work"
            elif now - newest(e.path) <= pred_days * 86400:
                yield e.path, "written within %g days" % pred_days
            else:
                yield e.path, None


def open_entry_words(plan, skip=()):
    """{study id: the words of its open work}: sweep/prune.py open_words() over this checkout's STUDIES.md and the
    frozen plan (design H11), plus the laptop's words this checkout lacks (prune.words_extra)"""
    sys.path.insert(0, os.path.join(ROOT, "sweep"))
    import prune
    w = prune.open_words(STUDIES_MD, plan_file=plan, skip=skip)
    for sid, extra in prune.words_extra(STUDIES_MD).items():
        if sid not in skip:
            w.setdefault(sid, set()).update(extra)
    return w


def words_skip():
    """why the classes that read study words (preds, run_preds) delete nothing now, else None: this site's STUDIES.md
    differs from the laptop's committed one (or CCORCH_HOLDS is missing or stale, which raises)"""
    sys.path.insert(0, os.path.join(ROOT, "sweep"))
    import prune
    return prune.words_current(STUDIES_MD)


STUDIES_MD = None     # --studies: this checkout's STUDIES.md unless a test names another


def reader_patterns(words):
    """{name pattern: reader file}: the path components (f-string fields as *) of the string literals in the committed
    readers of open entries: every .py under analysis/<open entry>/ and every analysis/ or tools/ .py an open entry's
    open work names (path, file name or stem). Glob and f-string readers name no run in the plan (zng_uq/benchmark.py:
    kit_A*_uq_{p}_me2_n*_t*_pre_*_seed*), so their literals are matched against each run's path components."""
    import ast, warnings
    names = set().union(*words.values()) if words else set()
    pats = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "analysis", "**", "*.py"), recursive=True)
                    + glob.glob(os.path.join(ROOT, "tools", "*.py"))):
        rel = os.path.relpath(f, ROOT)
        if not (rel.split(os.sep)[1] in words or {rel, os.path.basename(rel), os.path.splitext(os.path.basename(rel))[0]} & names):
            continue
        try:
            with warnings.catch_warnings():     # old escape sequences in readers' strings are not ours to report
                warnings.simplefilter("ignore")
                tree = ast.parse(open(f).read())
        except (SyntaxError, ValueError, OSError):
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.JoinedStr):
                lit = "".join(v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) else "*" for v in n.values)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                lit = n.value
            else:
                continue
            for c in lit.split("/"):
                if c not in CONTAINERS and len(re.sub(r"[^A-Za-z0-9]", "", c.replace("*", ""))) >= 6 and not re.search(r"\s", c):
                    pats.setdefault(c, rel)
    return pats


def run_pred_files(roots, plan=None):
    """(path, None) per stored per-event prediction file to delete, (path, why) per kept or input one (D678). A run's
    files are kept only when a committed reader of open work matches it (string literals, f-string fields as *), a live
    job names it, or they are under a day old: a run merely named by open work is deleted (D712); cc_disk's own record
    (this deletion) is left out"""
    import fnmatch
    words = open_entry_words(plan, skip=("cc_disk",)) if plan else {}
    pats = reader_patterns(words)
    exact = {c for c in pats if "*" not in c and "?" not in c and "[" not in c}
    wild = [c for c in pats if c not in exact]
    live = live_text()
    now = time.time()
    seen = set()
    for root in roots:
        if not os.path.isdir(root) or os.path.realpath(root) in seen:
            continue
        seen.add(os.path.realpath(root))
        for d, dns, fns in os.walk(root):
            for f in fns:
                p = os.path.join(d, f)
                if not RUN_PRED_RE.search(p) or os.path.islink(p):
                    continue
                run = re.split(r"/(?:%s)(?:/|$)" % "|".join(STAGES), d)[0]   # out of the stage subdirs to the run
                try:
                    age = now - os.lstat(p).st_mtime
                except OSError:          # vanished mid-walk
                    continue
                if "pool" in f:
                    yield p, "input"
                elif live is None:
                    yield p, "queue unreadable"
                elif any(re.search(r"(?<![\w.-])%s(?![\w.-])" % re.escape(x), live)   # a whole name, not a substring
                         for x in {os.path.relpath(run, root), os.path.basename(run)}):
                    yield p, "run named by a live job"
                elif (set(os.path.relpath(run, root).split(os.sep)) - CONTAINERS) & exact or any(
                        fnmatch.fnmatchcase(c, w) for c in set(os.path.relpath(run, root).split(os.sep)) - CONTAINERS
                        for w in wild):
                    c = next(c for c in os.path.relpath(run, root).split(os.sep) if c not in CONTAINERS and (
                        c in exact or any(fnmatch.fnmatchcase(c, w) for w in wild)))
                    w = c if c in exact else next(w for w in wild if fnmatch.fnmatchcase(c, w))
                    yield p, "read by %s of open work" % pats[w]
                elif age <= 86400:
                    yield p, "written within a day"
                else:
                    yield p, None


def candidates(scratch, scratch_days, classes=(), pred_days=7.0, plan=None, listed=None, roots=()):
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
    for kd in glob.glob(os.path.join(scratch, "amp_mmap_cache", "*")):     # format 3: <key>/<depth>/meta.json, the key whole
        fmts = {json.load(open(k)).get("key_doc", {}).get("format") for k in glob.glob(os.path.join(kd, "*", "meta.json"))}
        if fmts == {3} and MMAP_VERSION > 3 and not site_users(os.path.basename(kd)):
            yield "mmap", kd
    with os.scandir(scratch) as it:
        for e in it:
            if e.name.startswith(SCRATCH_PREFIXES) and now - e.stat(follow_symlinks=False).st_mtime > scratch_days * 86400:
                yield "scratch", e.path
    # only when asked: walking every zz_smoke run on Lustre took a listed-only pass past its 600 s (ccj_9c722f8dcb08)
    smokes = os.path.join(os.environ["PROJECT_DIR"], "runs", "zz_smoke") if "smoke_models" in classes else None
    g = subprocess.run(["git", "-C", ROOT, "grep", "-h", "-o", "zz_smoke_[A-Za-z0-9_.-]*"], capture_output=True, text=True)
    assert g.returncode in (0, 1), "git grep failed (%d): no smoke run can be shown unnamed" % g.returncode
    named = g.stdout.split()
    for r in sorted(glob.glob(os.path.join(smokes, "*/"))) if smokes else []:
        r = r.rstrip("/")
        files = [os.path.join(d, f) for d, _, fs in os.walk(r) for f in fs]
        if os.path.basename(r) in named or any(now - os.lstat(f).st_mtime <= scratch_days * 86400 for f in files):
            continue
        for f in files:
            if f.endswith(WEIGHTS) or "/models/" in f[len(r):]:
                yield "smoke_models", f
    inv = os.path.join(scratch, "zz_unshift", "inventory.json")
    if "mmap_shifted" in classes and os.path.exists(inv):
        for c in json.load(open(inv)).get("caches", []):
            p = os.path.join(scratch, "amp_mmap_cache", c["key"])
            if os.path.isdir(p) and not site_users(c["key"]):
                yield "mmap_shifted", p
    if "listed" in classes and listed:
        live = live_text()
        assert live is not None, "squeue unreadable: no listed run can be shown unused"
        kit = os.path.join(os.environ["PROJECT_DIR"], "runs", "kit")
        for ln in open(listed):
            rel = ln.strip()
            if not rel or rel.startswith("#"):
                continue
            partial = rel.startswith("!")      # "!runs/<run>": a killed attempt's dir, deleted though it holds its partial best.pt
            rel = rel.lstrip("!")
            pred = rel.startswith(PRED_PREFIXES)
            p = os.path.normpath(os.path.join(scratch if pred else os.environ["PROJECT_DIR"], rel))
            run = rel.split("_", 3)[3] if pred else os.path.relpath(p, kit).split(os.sep)[0]
            src = os.path.join(os.environ["PROJECT_DIR"], "runs", "catalog_v4_" + rel.split("_")[2], run) if pred else None
            rerun = not pred and os.path.dirname(os.path.dirname(p)) == os.path.join(os.environ["PROJECT_DIR"], "runs") \
                and "_rerun" in os.path.basename(p)      # a failed rerun dir runs/<sweep>/<trial>_rerun*
            assert partial or os.path.dirname(p) != os.path.join(os.environ["PROJECT_DIR"], "runs"), rel
            if partial:   # a killed run under runs/, or a rerun the quota cut mid-training (its best.pt is partial)
                assert os.path.dirname(p) == os.path.join(os.environ["PROJECT_DIR"], "runs") or rerun, rel
                run = os.path.basename(p)
            if rerun:
                run = os.path.basename(p)
            if not os.path.isdir(p):
                print("ABSENT listed %s" % rel)
            elif rerun and not partial and any(f.endswith(WEIGHTS) for _, _, fs in os.walk(p) for f in fs):
                print("KEPT listed %s: holds a model" % rel)
            elif run in live:
                print("KEPT listed %s: named by a live job" % rel)
            elif pred and not any(f.endswith(WEIGHTS) for _, _, fs in os.walk(src) for f in fs):
                print("KEPT listed %s: no kept model in %s to remake it" % (rel, src))
            else:
                if rerun and os.path.islink(p):   # a FA_RUNS_ON_SCRATCH run: its dir on SCRATCH, then the link
                    yield "listed", os.path.realpath(p)
                yield "listed", p
    if "catft" in classes:
        live = live_text()
        assert live is not None, "squeue unreadable: no dir can be shown unused"
        for n in CATFT:
            p = os.path.join(scratch, n)
            if os.path.isdir(p) and n in live:
                print("KEPT catft %s: named by a live job" % n)
            elif os.path.isdir(p):
                yield "catft", p
    if "lxplus_copy" in classes:
        p = os.path.join(os.environ["PROJECT_DIR"], "runs_from_lxplus")
        mark = os.path.join(scratch, "zz_cc_disk", "runs_from_lxplus.verified")
        if not os.path.isdir(p):
            print("ABSENT runs_from_lxplus")
        elif not os.path.exists(mark):
            print("KEPT runs_from_lxplus: no verification marker")
        elif open(mark).read().split() != [str(len(files_of(p))), str(apparent(p))]:
            print("KEPT runs_from_lxplus: files or bytes differ from the verified copy")
        else:
            yield "lxplus_copy", p
    if "mmap_listed" in classes and listed:
        for k in (ln.strip() for ln in open(listed)):
            p = os.path.join(scratch, "amp_mmap_cache", k)
            # a whole key, or one derived-feature set inside it (<key>/<caps>/feat_<hash>: a target change such as
            # fg_preproc's tree-diagram fix leaves the old set behind); kept while a live job names its key
            parts = k.split("/")
            if not k or k.startswith("#") or ".." in parts or not (
                    len(parts) == 1 or (len(parts) == 3 and parts[2].startswith("feat_"))):
                continue
            if not os.path.isdir(p):
                print("ABSENT mmap key %s" % k)
            elif site_users(parts[0]):
                print("KEPT mmap key %s: a live job names it" % k)
            else:
                yield "mmap_listed", p
    if "stale_alphas" in classes:      # a sidecar whose length differs from its pool's rows (load_alphas asserts on it); rewritten by tools/write_own_alphas.py
        import numpy as np
        from data_mmap import pool_rows
        for r in (os.environ["DATA_DIR"], os.path.join(scratch, "amp_data_cache")):
            for ap in sorted(glob.glob(os.path.join(r, "*.alphas.npy"))):
                pool = ap[:-len(".alphas.npy")] + ".npy"
                try:
                    if len(np.load(ap, mmap_mode="r")) != pool_rows(pool):
                        yield "stale_alphas", ap
                except (OSError, ValueError, KeyError) as e:      # no pool (orphan) or unreadable: left alone
                    print("SKIPPED stale_alphas %s: %s" % (ap, e))
    if "mg_listed" in classes and listed:
        import mg5_pipeline_final as mg
        for k in (ln.strip() for ln in open(listed)):
            if k and not k.startswith("#"):
                p = os.path.join(mg.WORK_DIR, k)
                if os.path.isdir(p):
                    yield "mg_listed", p
                else:
                    print("ABSENT mg output %s" % k)
    if "link_listed" in classes and listed:
        for k in (ln.strip() for ln in open(listed)):
            if k and not k.startswith("#"):
                p = os.path.join(os.environ["PROJECT_DIR"], k)
                if os.path.islink(p):
                    yield "link_listed", p
                else:
                    print("ABSENT link %s" % k)
    skip = words_skip() if {"run_preds", "preds"} & set(classes) else None
    for c in sorted({"run_preds", "preds"} & set(classes)) if skip else ():
        print("SKIPPED %s: %s; nothing of it is deleted" % (c, skip))
    if "run_preds" in classes and not skip:
        kept = {}
        for p, why in run_pred_files(roots, plan):
            if why:
                KEPT_ROWS.append((why, os.lstat(p).st_size, p))
                n, b = kept.get(why, (0, 0))
                kept[why] = (n + 1, b + os.lstat(p).st_size)
                if why == "input":
                    print("INPUT run_preds %s" % p)
            else:
                yield "run_preds", p
        for why, (n, b) in sorted(kept.items()):
            print("KEPT run_preds: %d files, %.2f GiB: %s" % (n, b / 2 ** 30, why))
    if "preds" in classes and not skip:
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
    ap.add_argument("--plan", default=os.path.join(ROOT, "plan", "plan.yaml"), help="the frozen plan (design H11)")
    ap.add_argument("--studies", default=None, help="STUDIES.md (default: this checkout's)")
    ap.add_argument("--list", default=None, help="listed: a committed file of run dirs / run preds dirs, one per line")
    ap.add_argument("--expect-gib", default="smoke=1.4,mmap=4.8,catft=17.0,lxplus_copy=27.0,scratch=2.2,smoke_models=7.0,preds=27.6,mmap_shifted=16.8,run_preds=30.0,mg_listed=0.1,stale_alphas=1.0,link_listed=0.001",
                    help="the inventory's apparent GiB per class (FA-ccin2p3-b949c4ee); a class listing over 2x is skipped")
    ap.add_argument("--run-roots", default=None, help="run_preds: comma-separated roots (default $PROJECT_DIR/runs, "
                    "$PROJECT_DIR/runs_from_lxplus, $RESULTS_DIR, $SWEEP_DIR)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    global STUDIES_MD
    STUDIES_MD = a.studies
    scratch = os.environ["SCRATCH"]
    import fcntl              # one pass at a time: the prune pass and a manual job raced on 2026-11-28 (ccj_a88b95e2bac7)
    os.makedirs(os.path.join(scratch, "zz_cc_disk"), exist_ok=True)
    lock = open(os.path.join(scratch, "zz_cc_disk", "delete_debris.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
    except OSError as e:      # EOS has no fcntl locks (lxplus); no prune pass runs there to race with
        print("no lock: %s" % e)
    keep = set(a.classes.split(","))
    pd = os.environ["PROJECT_DIR"]
    roots = a.run_roots.split(",") if a.run_roots else [os.path.join(pd, "runs"), os.path.join(pd, "runs_from_lxplus")] + [
        os.environ[k] for k in ("RESULTS_DIR", "SWEEP_DIR") if os.environ.get(k)]
    rows = [(c, apparent(p), p) for c, p in candidates(scratch, a.scratch_days, keep, a.pred_days, a.plan, a.list, roots)
            if c in keep]
    for c, _, p in rows:      # a direct child of SCRATCH or of its mmap cache root; a smoke model file under runs/zz_smoke/
        if c == "smoke_models":
            assert p.startswith(os.path.join(os.environ["PROJECT_DIR"], "runs", "zz_smoke") + "/") and os.path.isfile(p), p
        elif c == "listed":     # a run dir right under runs/kit, or its preds subdir
            kit = os.path.join(os.environ["PROJECT_DIR"], "runs", "kit")
            assert os.path.isdir(p) and (os.path.dirname(p) == kit or os.path.dirname(p) == os.path.dirname(kit) or (
                                         os.path.dirname(os.path.dirname(p)) == os.path.dirname(kit)
                                         and "_rerun" in os.path.basename(p)) or (
                                         os.path.dirname(os.path.dirname(p)) == os.path.join(scratch, "runs")
                                         and "_rerun" in os.path.basename(p)) or (os.path.basename(p) == "preds"
                                         and os.path.dirname(os.path.dirname(p)) == kit)
                                         or (os.path.dirname(p) == scratch
                                             and os.path.basename(p).startswith(PRED_PREFIXES))), p
        elif c == "run_preds":   # a prediction file under a run root, never a model, config, metric or log
            assert os.path.isfile(p) and RUN_PRED_RE.search(p) and "pool" not in os.path.basename(p) and any(
                p.startswith(os.path.join(r, "")) for r in roots), p
        elif c == "lxplus_copy":
            assert p == os.path.join(os.environ["PROJECT_DIR"], "runs_from_lxplus"), p
        elif c == "stale_alphas":
            assert p.endswith(".alphas.npy") and os.path.isfile(p), p
        elif c == "mg_listed":   # a process output right under the MadGraph work dir, never the install
            import mg5_pipeline_final as mg
            assert os.path.dirname(p) == mg.WORK_DIR.rstrip("/") and p.endswith(("_standalone", "_events")), p
        elif c == "link_listed":  # only a models -> ../models link two levels under runs/
            assert os.path.islink(p) and os.path.basename(p) == "models" and os.readlink(p) == "../models" and \
                os.path.dirname(os.path.dirname(os.path.dirname(p))).startswith(os.path.join(os.environ["PROJECT_DIR"], "runs")), p
        elif c == "catft":
            assert os.path.dirname(p) == scratch and os.path.basename(p) in CATFT, p
        elif c == "mmap_listed" and os.path.basename(p).startswith("feat_"):   # one feature set, two levels under a key
            assert os.path.dirname(os.path.dirname(os.path.dirname(p))) == os.path.join(scratch, "amp_mmap_cache"), p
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
    if KEPT_ROWS:               # what run_preds kept and why, for the report (preproc_settle zngarch readers, 2026-12-01)
        with open(a.manifest + ".kept.tsv", "w") as f:
            for r in KEPT_ROWS:
                f.write("%s\t%d\t%s\n" % r)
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
