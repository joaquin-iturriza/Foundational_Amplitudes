"""Free the space finished sweeps hold, keeping what they showed (the user's call of 2026-10-09: /sps/lpnhe at 98%,
half of runs/ was last models, most of the rest models of trials that lost their sweep).

Run on a site (through `site run`); without --apply it prints what it would delete. Per sweep with a run tree here
(runs/<sweep>/ and runs_from_lxplus/<sweep>/):
  1. a trial with a result at the sweep's top fidelity loses its last model (model_run<i>.pt[.gz]): it is read only to
     warm-start a higher fidelity; reported values and fine-tune parents are the best checkpoint
  2. once the sweep is finished here (nothing queued, running or unsubmitted, not HELD; a sweep/drive.py search, which
     has no jobs/ here, only once the driver wrote DRIVE_DONE in its sweep dir), every trial except its best
     (lowest val_loss at the top fidelity among this site's results) loses all its models
  4. ... and its plots (*.png, *.pdf) and prediction arrays (preds_*.npz)
A trial named as a fine-tune parent (fine_tune.pretrained_path) by any sweep config in the checkout or on this site is
never touched, nor is any trial of a sweep an open study holds (open_holds(): the active and held site items'
globs, which `site` passes as CCORCH_HOLDS, and the not-done sections' `- runs:` globs; without fresh holds nothing
is pruned). config.yaml, logs, metrics, data_stats.json and the tokenizer are always kept, so a run can be
re-scored or rerun from its config. The manifest comes before any deletion: per sweep, one PRUNE JSON line (every
trial's hp, fidelity, val_loss, per-process losses, run dir, what is deleted and its size) is printed to stdout and
flushed first (scripts/prune_site.sh appends it to the laptop's prune/<site>.jsonl), then runs/<sweep>/PRUNED.json is
written (to a temporary file renamed over it, so a failed write never truncates the old one). On a full disk that
write fails with ENOSPC, and pruning is exactly what frees the space: the deletion then proceeds on the strength of
the stdout copy already printed, and the file write is retried after it (a warning if it still fails). Any other
failure to write the manifest deletes nothing. A sweep that also ran on another site keeps its best here, so the
global best is kept wherever it ran.
  4b. --submit-logs: in a finished sweep's directory under SWEEP_DIR (on lxplus the 2 GB AFS home) the scheduler's
     bookkeeping (DAG manager output and logs, node logs, *.bak copies of the DyHPO state) is removed and trial
     stdout/stderr (*.out, *.err) gzipped in place
  5. --caches: pip's cache under $SCRATCH emptied; amp_data_cache entries untouched for --cache-days removed (both
     rebuilt on demand), except the pools of any process a recipe in the checkout names (recipes/**) and POOL_PREFIXES

    python sweep/prune.py [PREFIX ...] [--apply] [--caches] [--submit-logs] [--cache-days 30] [--every HOURS]
--every: skip this run if the last applied one on this site was less than HOURS ago (for the supervisor's upkeep).
"""
import argparse, errno, fnmatch, glob, json, os, re, shutil, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "sweep"))
import siteconf

SCRIPT_RUN_RE = re.compile(r"\bruns/([A-Za-z0-9_.-]+/trial_\d+)\b")
PARENT_RE = re.compile(r"fine_tune\.pretrained_path:\s*\S*?/(runs\S*?/[^/\s]+/[^/\s]+)/models/")
RUN_ROOTS = ("runs", "runs_from_lxplus")


def _size(p):
    try:
        return os.lstat(p).st_size
    except OSError:
        return 0


def parents():
    """Run dirs (relative tails, runs/<sweep>/<trial>) any sweep config names as a fine-tune parent."""
    tails = set()
    cfgs = glob.glob(os.path.join(REPO, "sweep", "**", "*.yaml"), recursive=True) + \
        glob.glob(os.path.join(siteconf.SWEEP_DIR, "*", "sweep_config*.yaml"))
    for f in cfgs:
        try:
            txt = open(f, errors="replace").read()
        except OSError:
            continue
        for m in PARENT_RE.finditer(txt):
            t = m.group(1)
            tails.add(t.split("/", 1)[1])            # <sweep>/<trial>, whichever run root it was under
    # a trial a job script starts from (SRC=runs/<sweep>/trial_N, --config-path ...): hp58 (runs/dancat_het_pre/
    # trial_0058, the catalog design runs' and fine-tunes' source) was named only there and lost its model on 2026-10-22
    for f in glob.glob(os.path.join(REPO, "scripts", "*.sh")) + glob.glob(os.path.join(REPO, "sweep", "*.py")):
        try:
            txt = open(f, errors="replace").read()
        except OSError:
            continue
        for m in SCRIPT_RUN_RE.finditer(txt):
            tails.add(m.group(1))
    return tails


def delta_runs():
    """Run dirs (relative tails, <sweep>/<trial>) the Delta plots evaluate (analysis/transfer/delta_runs_*.txt): a copy
    under runs_from_lxplus/ has no result files on this site, so rule 2 saw no best and took its models."""
    tails = set()
    for f in glob.glob(os.path.join(REPO, "analysis", "transfer", "delta_runs_*.txt")):
        for line in open(f):
            parts = line.strip().rstrip("/").split("/")
            if len(parts) >= 2:
                tails.add("/".join(parts[-2:]))
    return tails


def results(sweep):
    """{hp: (t_steps, val_loss, proc_val_losses)} at each hp's highest fidelity, from this site's result files."""
    out = {}
    rd = getattr(siteconf, "RESULTS_DIR", siteconf.SWEEP_DIR)
    for f in glob.glob(os.path.join(rd, sweep, "results", "hp*.json")):
        m = re.match(r"hp(\d+)_t(\d+)_", os.path.basename(f))
        if not m:
            continue
        try:
            r = json.load(open(f))
            v = float(r["val_loss"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        hp, t = int(m.group(1)), int(m.group(2))
        if hp not in out or t > out[hp][0] or (t == out[hp][0] and v < out[hp][1]):
            out[hp] = (t, v, r.get("proc_val_losses"))
    return out


def top_fidelity(sweep):
    for f in (os.path.join(siteconf.SWEEP_DIR, sweep, "sweep_config.yaml"),
              os.path.join(REPO, "sweep", f"sweep_config_{sweep}.yaml")):
        try:
            import yaml
            c = yaml.safe_load(open(f))
            return max(c["fidelity_schedule"]["t_steps"])
        except Exception:
            continue
    return None


def live_dags():
    """Sweeps with a DAG manager in the HTCondor queue (idle, running or held): their unsubmitted nodes and DAGMan's
    own files (nodes log, lock, rescue) are still in use, though no node may be queued."""
    if siteconf.CLUSTER.get("scheduler") != "htcondor":
        return set()
    import subprocess
    r = subprocess.run(["condor_q", "-constraint", "JobUniverse == 7", "-af", "JobBatchName"],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("condor_q failed (%d): %s" % (r.returncode, r.stderr.strip()[-300:]))
    return {re.sub(r"_\d{4}$", "", b) for b in r.stdout.split()}


def newest_mtime(td):
    """Newest mtime under td; a file deleted between os.walk and stat (a running job) is skipped."""
    ts = []
    for dp, _, fs in os.walk(td):
        for f in fs:
            try:
                ts.append(os.path.getmtime(os.path.join(dp, f)))
            except FileNotFoundError:
                pass
    return max(ts or [0])


def finished(sweep, q, dags=frozenset()):
    d = os.path.join(siteconf.SWEEP_DIR, sweep)
    if not os.path.isdir(d) or os.path.exists(os.path.join(d, "HELD")) or sweep in dags:
        return False
    run, qd = q.get(sweep, (0, 0, []))[:2]
    if run or qd:
        return False
    if os.path.exists(os.path.join(d, "MOVED_TO")):
        return True                                  # what ran here is over; the rest runs elsewhere
    if not os.path.isdir(os.path.join(d, "jobs")):
        # a search sweep/drive.py runs: no jobs/ and no registry entry, its trials (sweep/trial_job.sh) invisible to
        # the queue by name; over only once the driver wrote DRIVE_DONE
        return os.path.exists(os.path.join(d, "DRIVE_DONE"))
    try:
        from sweep_manager import DEFAULT_REGISTRY, load_registry
        e = load_registry(DEFAULT_REGISTRY)["sweeps"].get(sweep)
    except Exception:
        e = None
    if e is not None:
        sub = set(e.get("submitted_scripts", []))
        if any(f not in sub for f in glob.glob(os.path.join(d, "jobs", "trial_*.sh"))):
            return False                             # generated, not yet fed to the queue
    return True


RECENT_H = 6       # a trial dir written to this recently may belong to a live run: never touched


OPEN_STATUS = ("running", "waiting_user", "held")
HOLDS_MAX_AGE_H = 6   # the prune's own --every 6: CC's prune is a queued CPU job, run with holds read one interval earlier


HEADING = re.compile(r"^## ([A-Za-z0-9_.-]+):", re.M)   # a section's heading; another `## ` line stays in its section


def sections_text(text):
    """{study id: {"done", "runs", "text"}} of a STUDIES.md text's sections (`## <id>: <title>`): done when its
    `- status:` line starts with done; runs, the globs of its `- runs: <globs>` line (comma-separated, as the item's
    --match). Only a line of the heading's shape starts a section (tools/studies_index.py sections() splits the same
    way)."""
    out = {}
    hs = list(HEADING.finditer(text))
    for h, nxt in zip(hs, hs[1:] + [None]):
        chunk = text[h.start() + 3:nxt.start() - 1] if nxt else text[h.start() + 3:]   # less the newline before nxt
        st = re.search(r"^- status:[ \t]*(.*)$", chunk, re.M)
        runs = re.search(r"^- runs:\s*(.*)$", chunk, re.M)
        out[h.group(1)] = {"done": bool(st) and st.group(1).strip().lower().startswith("done"),
                           "runs": [g.strip(" `") for g in runs.group(1).split(",") if g.strip(" `")] if runs else [],
                           "text": chunk}
    return out


def sections(path=None):
    """sections_text() of the STUDIES.md file here; an unreadable STUDIES.md raises: no blind prune."""
    return sections_text(open(path or os.path.join(REPO, "STUDIES.md")).read())


def _frozen_plan(plan_file=None):
    """plan/plan.yaml's entries: frozen since 2026-12-17 (91020ccbc), kept as the record design H11 reads"""
    import yaml
    return yaml.safe_load(open(plan_file or os.path.join(REPO, "plan", "plan.yaml")))["entries"]


def ccorch_holds(now=None):
    """CCORCH_HOLDS as `site` exported it: {"ts", "holds": [[item, glob]], "studies_blob"}, read from the run registry on
    the laptop at each command. Raises when missing (a command started by hand or by an old `site`) or older than
    HOLDS_MAX_AGE_H (a queued job that waited too long): nothing is deleted blind."""
    raw = os.environ.get("CCORCH_HOLDS")
    if not raw:
        raise RuntimeError("CCORCH_HOLDS not set: holds come from the run registry through `site`; nothing is deleted")
    h = json.loads(raw)
    if h.get("holds_incomplete"):
        raise RuntimeError("CCORCH_HOLDS incomplete: %s; nothing is deleted" % h["holds_incomplete"])
    age = ((now or time.time()) - float(h["ts"])) / 3600
    if age > HOLDS_MAX_AGE_H:
        raise RuntimeError("CCORCH_HOLDS read %.1f h ago (over %d h): nothing is deleted; the next pass reads fresh ones"
                           % (age, HOLDS_MAX_AGE_H))
    return h


def open_holds(studies=None, plan_file=None, now=None):
    """[(study or item id, sweep glob)] whose runs are never pruned (design H11): every active and held site item's
    --match and, from the laptop's STUDIES.md, every not-done section's `- runs:` globs and its item's --match whatever
    the item's status (CCORCH_HOLDS), plus the `- runs:` globs of STUDIES.md's not-done sections, plus a frozen plan entry's
    `match` while no section of its id exists or that section is not done (a study done in its section is prunable
    again, D19). llm_compare's untuned control lost its model on 2026-11-24 while its entry was open."""
    holds = [(i, g) for i, g in ccorch_holds(now)["holds"]]
    secs = sections(studies)
    holds += [(sid, g) for sid, s in secs.items() if not s["done"] for g in s["runs"]]
    holds += [(e["id"], g.strip()) for e in _frozen_plan(plan_file) if e.get("status") in OPEN_STATUS
              and not secs.get(e["id"], {}).get("done") for g in (e.get("match") or "").split(",") if g.strip()]
    holds = [(i, family_glob(g)) for i, g in holds]
    # a glob that matches every name (hp_defaults' item --match `*`: a scan reads every sweep) would hold all runs and
    # stop D19's prune of done work: dropped where the study also names its runs (its section's `- runs:` line, which
    # `site` passes from the laptop); kept otherwise, the safe direction, and said (scripts/prune_site.sh exits 1 on it)
    every = lambda g: set(g) <= set("*?")
    named = {i for i, g in holds if not every(g)}
    for i in sorted({i for i, g in holds if every(g) and i not in named}):
        print("SUMMARY holds: %s holds every run (a --match or runs: glob matching every name): nothing is pruned "
              "until its section's `- runs:` line names its runs" % i, flush=True)
    return [(i, g) for i, g in holds if not (every(g) and i in named)]


def family_glob(g):
    """a hold as the glob of a top-level name under runs/: an item's --match may be a path (`runs/tp*_rerun`,
    `runs/catalog_norm/*`), and holds are matched against sweep / family names, so the run root is stripped and the
    first component kept (over-holding a whole family is the safe direction)"""
    g = g.strip().strip("/")
    for r in RUN_ROOTS:
        if g.startswith(r + "/"):
            g = g[len(r) + 1:]
            break
    return g.split("/")[0] or g


def git_blob(path):
    """`git hash-object <path>`, without git"""
    import hashlib
    b = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def words_current(studies=None, now=None):
    """None when the word holds read here are the laptop's: this checkout's STUDIES.md is the laptop's committed one
    (CCORCH_HOLDS' studies_blob, the laptop's `git rev-parse HEAD:STUDIES.md`), or it is the one at the site's commit
    (base_blob) and CCORCH_HOLDS carries the words the laptop's has beyond it (extra, words_extra()); else why not: a
    site's copy can lag without limit, and the word holds read it"""
    h = ccorch_holds(now)
    want = h.get("studies_blob")
    have = git_blob(studies or os.path.join(REPO, "STUDIES.md"))
    if not want:
        return "the laptop's STUDIES.md blob was not passed"
    if want == have or (have == h.get("base_blob") and isinstance(h.get("extra"), dict)):
        return None
    return "STUDIES.md here (%s) is neither the laptop's (%s) nor the site commit's the laptop read (%s)" % (
        have[:10], want[:10], (h.get("base_blob") or "none passed")[:10])


def words_extra(studies=None, now=None):
    """{study id: words} the laptop's STUDIES.md holds beyond this checkout's (CCORCH_HOLDS' extra, when this checkout's
    blob is its base_blob; {} when this checkout's is the laptop's). Callers check words_current() first."""
    h = ccorch_holds(now)
    have = git_blob(studies or os.path.join(REPO, "STUDIES.md"))
    if have != h.get("studies_blob") and have == h.get("base_blob"):
        return {k: set(v) for k, v in (h.get("extra") or {}).items()}
    return {}


def words_delta(head_text, base_text, plan_file=None):
    """{study id: [words]} that open_words(head, past=()) has and open_words(base, past=()) lacks, per study (the
    union of both is open_words(head) for every study: run on the laptop, for a site whose checkout holds base).
    Only changed sections are read; the frozen plan is loaded only when a plan entry counts in head but not in base
    (its section done in base, absent or not done in head)."""
    hs, bs = sections_text(head_text), sections_text(base_text)
    tok = lambda t: set(re.findall(r"[A-Za-z0-9_.*-]+", t))
    out = {}
    for sid, s in hs.items():
        if s["done"]:
            continue
        b = bs.get(sid)
        if b and not b["done"] and b["text"] == s["text"]:
            continue
        new = tok(s["text"]) - (tok(b["text"]) if b and not b["done"] else set())
        if new:
            out[sid] = new
    need = {sid for sid, b in bs.items() if b["done"] and not hs.get(sid, {}).get("done")}
    if need:
        import yaml
        for e in _frozen_plan(plan_file):
            if e.get("id") in need and e.get("status") not in ("done", "withdrawn"):
                out.setdefault(e["id"], set()).update(tok(yaml.safe_dump(e)))
    return {k: sorted(v) for k, v in out.items()}


def section_holds_main(argv):
    """`prune.py section-holds`: run by `site` on the laptop (projects.toml holds_sections_cmd) at each command: one JSON
    line {study id: its `- runs:` globs} for every section not done in the committed STUDIES.md or the working one
    (a section edit not yet committed holds too; a site's checkout lags both). `site` adds each one's item --match,
    whatever the item's status, to CCORCH_HOLDS: a study whose item is done is held while its section is open."""
    ap = argparse.ArgumentParser(prog="prune.py section-holds")
    ap.add_argument("--repo", default=REPO)
    repo = ap.parse_args(argv).repo
    git = __import__("subprocess").run(["git", "-C", repo, "show", "HEAD:STUDIES.md"], capture_output=True, text=True,
                                       check=True).stdout
    out = {}
    for text in (git, open(os.path.join(repo, "STUDIES.md")).read()):
        for sid, sec in sections_text(text).items():
            if not sec["done"]:
                out.setdefault(sid, set()).update(sec["runs"])
    print(json.dumps({k: sorted(v) for k, v in out.items()}, separators=(",", ":")))


def words_delta_main(argv):
    """`prune.py words-delta --base <commit>`: run by `site` on the laptop (projects.toml holds_words_cmd) for an
    upkeep command on a site whose checkout is at <commit>: one JSON line {"base_blob", "extra"}."""
    ap = argparse.ArgumentParser(prog="prune.py words-delta")
    ap.add_argument("--base", required=True)
    a = ap.parse_args(argv)
    git = lambda *x: __import__("subprocess").run(["git", "-C", REPO] + list(x), capture_output=True, text=True,
                                                   check=True).stdout
    base_blob = git("rev-parse", "%s:STUDIES.md" % a.base).strip()
    extra = words_delta(git("show", "HEAD:STUDIES.md"), git("show", "%s:STUDIES.md" % a.base))
    print(json.dumps({"base_blob": base_blob, "extra": extra}, separators=(",", ":")))


def open_words(studies=None, plan_file=None, skip=(), past=("findings", "history", "evidence", "dead_ends")):
    """{study id: the words of its open work}: every not-done section's text, plus the frozen plan words (every field
    but the past-only ones, D606; past=() for the whole record) of a not-done entry whose section is absent or not done. Callers check
    words_current() first: these come from this checkout's STUDIES.md."""
    secs = sections(studies)
    w = {sid: set(re.findall(r"[A-Za-z0-9_.*-]+", s["text"])) for sid, s in secs.items()
         if not s["done"] and sid not in skip}
    import yaml
    for e in _frozen_plan(plan_file):
        if e.get("status") in ("done", "withdrawn") or e.get("id") in skip or secs.get(e.get("id"), {}).get("done"):
            continue
        w.setdefault(e["id"], set()).update(re.findall(r"[A-Za-z0-9_.*-]+", yaml.safe_dump(
            {k: v for k, v in e.items() if k not in past})))
    return w


def plan_sweep(sweep, q, protect, apply, dags=frozenset(), exclude=(), holds=()):
    if any(sweep.startswith(x) for x in exclude):
        return None
    import fnmatch
    hold = [i for i, g in holds if fnmatch.fnmatchcase(sweep, g)]
    if hold:
        for root in RUN_ROOTS:
            for td in sorted(glob.glob(os.path.join(siteconf.PROJECT_DIR, root, sweep, "trial_*"))):
                print("PROTECTED %s (open study %s)" % (os.path.relpath(td, siteconf.PROJECT_DIR), hold[0]))
        return None
    tf = top_fidelity(sweep)
    res = results(sweep)
    # unknown top fidelity: no rule may assume a result is final (rule 1 would take a warm start's model)
    done = {hp for hp, (t, v, _) in res.items() if tf is not None and t >= tf}
    fin = finished(sweep, q, dags)
    best = min(done, key=lambda h: res[h][1]) if done else None
    trials, freed = [], 0
    for root in RUN_ROOTS:
        for td in sorted(glob.glob(os.path.join(siteconf.PROJECT_DIR, root, sweep, "trial_*"))):
            m = re.match(r"trial_(\d+)", os.path.basename(td))
            hp = int(m.group(1)) if m else None
            rec = {"run_dir": os.path.relpath(td, siteconf.PROJECT_DIR), "hp": hp, "deleted": [], "bytes": 0}
            if hp in res:
                rec.update(t_steps=res[hp][0], val_loss=res[hp][1], proc_val_losses=res[hp][2])
            tail = "%s/%s" % (sweep, os.path.basename(td))
            newest = newest_mtime(td)
            if tail in protect:
                rec["kept"] = "fine-tune parent"
            elif time.time() - newest < 3600 * RECENT_H:
                rec["kept"] = "written to in the last %d h: everything" % RECENT_H
            else:
                kill = []
                models = glob.glob(os.path.join(td, "models", "*.pt")) + glob.glob(os.path.join(td, "models", "*.pt.gz"))
                if fin and done and hp != best and (hp in res or time.time() - newest > 86400):
                    kill += models                                                        # rule 2
                    kill += [os.path.join(dp, f) for dp, _, fs in os.walk(td) for f in fs
                             if f.endswith((".png", ".pdf")) or re.match(r"preds_\w+\.npz$|plots(\.\d+)?\.tar$", f)]   # rule 4
                    rec["kept"] = "config, logs, metrics, data_stats"
                elif hp in done:
                    has_best = any("_best.pt" in os.path.basename(f) for f in models)
                    if has_best:
                        kill += [f for f in models if re.match(r"model_run\d+\.pt(\.gz)?$", os.path.basename(f))]  # rule 1
                    rec["kept"] = "best checkpoint" + (" (the sweep's best)" if hp == best else "")
                else:
                    rec["kept"] = "unfinished trial: everything"
                for f in sorted(set(kill)):
                    rec["deleted"].append(os.path.relpath(f, td))
                    rec["bytes"] += _size(f)
            freed += rec["bytes"]
            trials.append(rec)
    if not trials:
        return None
    man = {"sweep": sweep, "site": siteconf.SITE, "when": time.strftime("%Y-%m-%d %H:%M"), "finished": fin,
           "top_fidelity": tf, "best_hp": best, "freed_bytes": freed, "trials": trials}
    if freed:
        print("PRUNE " + json.dumps(man), flush=True)         # the first copy of the manifest, before any deletion
    if apply and freed:
        mf = os.path.join(siteconf.PROJECT_DIR, "runs", sweep, "PRUNED.json")
        try:
            write_manifest(mf, man)
            retry = False
        except OSError as e:
            if e.errno != errno.ENOSPC:
                raise                                         # not a full disk: nothing is deleted
            print("PRUNE_WARN %s: PRUNED.json not written (disk full); deleting on the stdout copy, then retrying"
                  % sweep, flush=True)
            retry = True
        for rec in trials:
            td = os.path.join(siteconf.PROJECT_DIR, rec["run_dir"])
            for f in rec["deleted"]:
                try:
                    os.remove(os.path.join(td, f))
                except FileNotFoundError:
                    pass
        if retry:
            try:
                write_manifest(mf, man)
                print("PRUNE_WARN %s: PRUNED.json written after the deletion" % sweep, flush=True)
            except OSError as e:
                print("PRUNE_WARN %s: PRUNED.json still not written (%s); the PRUNE line above is the only record"
                      % (sweep, e), flush=True)
    return man


def write_manifest(mf, man):
    """Append man to the list in mf through a temporary file renamed over it: a write that fails (ENOSPC) leaves the
    old manifest whole and removes its own temporary file."""
    os.makedirs(os.path.dirname(mf), exist_ok=True)
    old = []
    if os.path.exists(mf):
        try:
            old = json.load(open(mf))
            old = old if isinstance(old, list) else [old]
        except ValueError:
            old = []
    tmp = mf + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(old + [man], f, indent=1)
        os.replace(tmp, mf)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def submit_logs(sweep, apply):
    d = os.path.join(siteconf.SWEEP_DIR, sweep)
    freed = 0
    for dp, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(dp, f)
            if re.search(r"\.dag\.(dagman\.(out|log)|nodes\.log|metrics|lock)$|\.dag\.rescue\d+$|\.bak$", f) or \
                    (f.endswith(".log") and "/output" not in dp and f.startswith(("sweep_", "trial_"))):
                freed += _size(p)
                if apply:
                    os.remove(p)
            elif f.endswith((".out", ".err")) and _size(p) > 4096:
                import gzip
                n = _size(p)
                if apply:
                    with open(p, "rb") as fi, gzip.open(p + ".gz", "wb") as fo:
                        shutil.copyfileobj(fi, fo)
                    os.remove(p)
                    freed += n - _size(p + ".gz")
                else:
                    freed += int(0.85 * n)
    return freed


# generated catalog pools (hours of MadEvent each): never pruned
POOL_PREFIXES = ("v4_", "pp13v4_", "pp13_", "dsh_", "ee4_")
RECIPE_NAME_RE = re.compile(r"""["']?\bname["']?\s*:\s*["']?([A-Za-z0-9][\w.+-]*)""")


def recipe_names():
    """Every process name a recipe in the checkout lists: their pools are never pruned (2026-11-22: the 1491
    catalog_daniel dc_*_train pools, MadEvent, were deleted here at 30 days while llm_compare's recipe read them)."""
    names = set()
    for f in glob.glob(os.path.join(REPO, "recipes", "**", "*.y*ml"), recursive=True) + \
            glob.glob(os.path.join(REPO, "recipes", "**", "*.json"), recursive=True):
        try:
            names |= set(RECIPE_NAME_RE.findall(open(f, errors="replace").read()))
        except OSError:
            continue
    return names


def _named(base, names):
    """True when the basename starts with a recipe process name followed by '_' (pool files are <name>_<...>)."""
    parts = base.split("_")
    return any("_".join(parts[:k]) in names for k in range(1, len(parts)))


def caches(days, apply):
    freed = 0
    pip = os.path.join(siteconf.SCRATCH, "pip-cache")
    if os.path.isdir(pip):
        for dp, _, fs in os.walk(pip):
            freed += sum(_size(os.path.join(dp, f)) for f in fs)
        if apply:
            shutil.rmtree(pip, ignore_errors=True)
    cut = time.time() - 86400 * days
    names = recipe_names()
    if not names:                    # recipes unreadable: never prune blind
        raise RuntimeError("prune --caches: no recipe process names read under %s/recipes" % REPO)
    for f in glob.glob(os.path.join(siteconf.SCRATCH, "amp_data_cache", "**", "*"), recursive=True):
        base = os.path.basename(f)
        if os.path.isfile(f) and not base.startswith(POOL_PREFIXES) and not _named(base, names) and max(os.path.getmtime(f), os.path.getatime(f)) < cut:
            freed += _size(f)
            if apply:
                os.remove(f)
            else:
                print("CACHE_DRY", f)       # print-only: what an --apply would delete (scripts/job_prune_dryrun.sh)
    return freed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefixes", nargs="*", default=[""])
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--caches", action="store_true")
    ap.add_argument("--submit-logs", action="store_true")
    ap.add_argument("--cache-days", type=float, default=30)
    ap.add_argument("--exclude", nargs="*", default=[], help="sweep name prefixes never touched")
    ap.add_argument("--every", type=float, help="skip unless the last applied prune here is older than this (hours)")
    a = ap.parse_args()
    stamp = os.path.join(siteconf.SWEEP_DIR, ".last_prune")
    if a.every and a.apply and os.path.exists(stamp) and time.time() - os.path.getmtime(stamp) < 3600 * a.every:
        print("SUMMARY %s: last prune %.1f h ago, next after %.0f h" % (
            siteconf.SITE, (time.time() - os.path.getmtime(stamp)) / 3600, a.every))
        return
    from rebalance import _queue
    q = _queue()                     # raises on a failed scheduler query: nothing is pruned blind
    dags = live_dags()
    protect = parents() | delta_runs()
    holds = open_holds()            # raises without fresh registry holds: no blind prune
    names = set()
    for root in RUN_ROOTS:
        for d in glob.glob(os.path.join(siteconf.PROJECT_DIR, root, "*")):
            n = os.path.basename(d)
            if os.path.isdir(d) and any(n.startswith(p) for p in a.prefixes):
                names.add(n)
    total, nsw = 0, 0
    for n in sorted(names):
        man = plan_sweep(n, q, protect, a.apply, dags, a.exclude, holds)
        if man and man["freed_bytes"]:
            total += man["freed_bytes"]; nsw += 1         # its PRUNE line was printed by plan_sweep, before deleting
    print("SUMMARY %s %s: %d sweeps, %.1f GB %s; %d parent trials protected" % (
        siteconf.SITE, "applied" if a.apply else "dry run", nsw, total / 1e9, "freed" if a.apply else "to free",
        len(protect)))
    if a.apply:
        try:
            open(stamp, "w").close()
        except OSError as e:                              # a full disk must not stop the submit-log and cache passes
            print("PRUNE_WARN stamp %s not written: %s" % (stamp, e), flush=True)
    if a.submit_logs:
        sl = sum(submit_logs(n, a.apply) for n in sorted(names)
                 if finished(n, q, dags) and not any(n.startswith(x) for x in a.exclude)
                 and not any(fnmatch.fnmatchcase(n, g) for _, g in holds))
        print("SUMMARY submit logs: %.2f GB %s" % (sl / 1e9, "freed" if a.apply else "to free (estimate)"))
    if a.caches:
        c = caches(a.cache_days, a.apply)
        print("SUMMARY caches: %.1f GB %s" % (c / 1e9, "freed" if a.apply else "to free"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["words-delta"]:
        words_delta_main(sys.argv[2:])
    elif sys.argv[1:2] == ["section-holds"]:
        section_holds_main(sys.argv[2:])
    else:
        main()
