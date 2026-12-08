#!/usr/bin/env python3
"""One submission guard (agent redesign, step B2), PreToolUse(Bash). The checks of placement_guard.sh, design_guard.py,
hpo_guard.sh and the Bash half of plot_guard.sh, on one reading of the command (cmdparse.py), plus the GPU budget.
A command is refused (exit 2, every reason found) when
  placement  it runs raw sbatch / condor_submit; it streams bulk data through this laptop (ssh | ssh, scp or rsync
             between two remote ends, sshfs mounts); or it is a named submission (`site submit <site> <project>`, or
             `site run <site> <project> -- ...` that submits) with no unit left for that site in the last `site pick`
             (~/.local/share/ccorch/placement/<project>.json, 60 min; a unit is spent per submission). `auto` passes.
  design     a submission for a plan entry (`site submit|launch add ... --item X`, `site run --item X -- <submits>`,
             scripts/launch_*.sh X) whose entry has no design recorded in the last DESIGN_H hours passed by the design
             reviewer (a REREAD=<run> of the entry under its passed design passes); `plan design-pass|design-fix` from
             anyone but the design-reviewer subagent.
  hpo        (a NOTE, never a refusal: a pattern guessed from the script's text, CLAUDE.md "a hook blocks only on a fact it
             reads for certain") an sbatch or site submit of a script that is a job array feeding a hyperparameter a
             per-task variable (allowlist .claude/hpo_grid_allowlist.txt); it reaches the agent as additionalContext.
  plot       a run.py invocation or a submitted script that turns plotting off (allowlist
             .claude/plot_disable_allowlist.txt); plot_guard.sh keeps the Write half.
  budget     a GPU submission (`site submit` of a script that asks for a GPU) without --est-gpu-hours; or one whose
             estimate plus the item's GPU submissions of the last 60 min (registry runs.est_gpu_hours) passes 30 GPU-h
             (the same on every site, Jean Zay included, D769), unless the item's recorded cost
             (items.est_gpu_hours, set from the decision that approved it) covers that total (CLAUDE.md, What you may do: GPU budget).
             The early warning only: the budget is enforced at the site's submission gate (site_gate.py beside the
             site tool), which every sbatch / condor_submit passes, launch scripts and sweep_manager included.
  epoch      a FA training job (job_catalog_v3_short-style scripts) whose steps x batch size is under its training set
             (under one epoch), unless `--env SUBEPOCH_OK=1` (see epoch_count).
  wall       a job_catalog_v3_short.sh job whose --hdr=--time is below the wall time its own check (tools/short_wall.py, run
             by the job at start) needs for the arm, the --env values (LONG_*, GROW_K, ...) and the mode (see wall_need).
  cache      a `site run <site> FA -- ... rm ... amp_mmap_cache/<key>` while a RUNNING or queued FA job on that site names
             the key in its log or config (tools/cache_guard.py); a deletion of the whole root counts every such job.
  rundir     a job of RUNDIR_OF (scripts/job_datasaving_parent.sh) whose run dir (its which + tag=) already exists on
             the named site: its run would abort at start (BaseExperiment._init_directory).
  data       a FA training job whose recipe's pools are not prebuilt on the named site (tools/check_site_data.py run
             there), unless it is chained afterok on that site's prebuild run of the recipe (see data()).
  interactive  an eval-only submission (REREAD=, or a script named eval/score/zero_shot) under 1 GPU-h without
             --interactive, or a `site run --job` eval, while the site's interactive partition has a free GPU.
Each check's verdict is the old guard's on the same command (tests/test_hooks_real.py replays the night's submissions
through both). It fails closed on a submission like design_guard did; a command that submits nothing is never refused.
Env for tests: the PLAN_* variables of tools/plan.py; SUBMIT_RUNS_DB (default the site registry); HOME (placement)."""
import contextlib, fcntl, hashlib, json, os, re, shlex, sqlite3, sys, time

HOOKS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HOOKS)
import cmdparse  # noqa: E402

HERE = os.path.dirname(os.path.dirname(HOOKS))
REPO = os.environ.get("CLAUDE_PROJECT_DIR") or HERE
RUNS_DB = os.environ.get("SUBMIT_RUNS_DB") or os.path.expanduser("~/.local/share/ccorch/runs.db")
PLACEMENT_MAX_AGE = 3600
BUDGET_GPU_H, BUDGET_WINDOW_S = 30.0, 3600   # Jean Zay has no lower limit (D769)
RAW_SUBMIT = re.compile(r"(^|[;&|(]|\$\()\s*(sbatch|condor_submit|condor_submit_dag)([^A-Za-z0-9_]|$)", re.M)
HP_RE = (r"(training\.(lr|clip_grad_norm|clip_grad_value|regularization_lambda|cosanneal_warmup_frac|cosanneal_eta_min|"
         r"heterosc_beta|ema_decay|sampler_alpha_ema)|fine_tune\.(lr_scale|layer_decay))")
K1 = "plot"           # assembled so this file never contains a literal match
OFF_RE = re.compile(r"(^|\s)%s=(false|False)|(^|\s)%s:\s*'?(false|False)|%sting\.[a-zA-Z_]+=(false|False)|"
                    r"%sting\.[a-zA-Z_]+:\s*'?(false|False)" % (K1, K1, K1, K1))
GPU_ASK = re.compile(r"^\s*#SBATCH\s+(?:--gres=gpu|--gpus(?:-per-\w+)?[= ]|-G\s*\d)|^\s*request_gpus\s*=\s*[1-9]", re.M)


def _path(s):
    return s if os.path.isabs(s) else os.path.join(REPO, s)


def _allowlisted(name, text, mode):
    """hpo: a line equal to the script's path or repo-relative path; plot: a line that is a substring of text."""
    p = os.path.join(REPO, ".claude", name)
    if not os.path.exists(p):
        return False
    for line in open(p):
        line = line.split("#")[0].strip()
        if line and ((mode == "eq" and line in text) or (mode == "sub" and line in text[0])):
            return True
    return False


# ------------------------------------------------------------------ placement (placement_guard.sh)
def bulk(cmd):
    try:
        lx = shlex.shlex(cmd, posix=True, punctuation_chars=True)
        lx.whitespace_split = True
        toks = list(lx)
    except ValueError:
        return None
    starts = {"|", ";", "&&", "||", "(", "&", "$("}
    heads = [t for i, t in enumerate(toks) if i == 0 or toks[i - 1] in starts]
    mounts = {m for t in toks for m in re.findall(r"/mnt/(eos|afs|ccin2p3)\b", t)}
    remote = [t for t in toks if re.match(r"^[A-Za-z0-9_.@-]+:(/|~|[^/]*$)", t) and not t.startswith("http")]
    if heads.count("ssh") >= 2 and "|" in toks:
        return "an `ssh ... | ssh ...` pipe streams the data through this laptop"
    if "ssh" in heads and mounts:
        return "mixing an sshfs mount with ssh streams the data through this laptop"
    if any(h in ("scp", "rsync") for h in heads) and len(remote) >= 2:
        return "scp/rsync between two remote ends streams the data through this laptop"
    if any(h in ("cp", "rsync", "tar", "mv") for h in heads) and len(mounts) >= 2:
        return "copying between two sshfs mounts streams the data through this laptop"
    return None


def named_submissions(scan):
    subs = [m.group(1, 2) for m in re.finditer(r"(?:^|[;&|(]|\$\()\s*site\s+submit\s+(\S+)\s+(\S+)\s+(\S+)([^;&|\n]*)", scan, re.M)
            # a site-bound CPU maintenance script acts on its own site's files: placement is not a choice
            if not _allowlisted("site_bound_allowlist.txt", {m.group(3)}, "eq")
            and not re.search(r"(?:^|\s)--check(?:\s|$)", m.group(4).split(" -- ")[0])   # --check submits nothing
            # a CPU-only job (readable script with no GPU request, none in the flags) needs no pick allotment
            and (asks_gpu(m.group(3)) or re.search(r"gres=gpu|--gpus|\s-G\s*\d", m.group(4).split(" -- ")[0]))]
    if re.search(r"sweep_manager\.py\s+submit|generate_sweep\.py[^;|&]*--submit|condor_submit|sbatch", scan):
        subs += [m.group(1, 2) for m in re.finditer(r"(?:^|[;&|(]|\$\()\s*site\s+run\s+(\S+)\s+(\S+)", scan, re.M)]
    return sorted(set(subs))


def placement(cmd, scan):
    if RAW_SUBMIT.search(scan):
        return ["placement: raw sbatch/condor_submit. Submit through the site tool so the run is registered and "
                "placed:   site pick <project> --jobs N [--groups G --mem 8G]   then   site submit auto <project> "
                "<script> [-- args]"]
    b = bulk(cmd)
    if b:
        return ["placement: %s. Move data site to site:   site copy <project> <src-site> <dst-site> <path...> "
                "[--to DIR] [--overwrite]   (results back here: site fetch <run>; code to a site: site sync)" % b]
    # a pipe masks the exit status: a refused submit then exits 0, no failure event fires, and the pick unit stays spent
    if re.search(r"(?:^|[;&|(]|\$\()\s*site\s+submit\b[^;\n&]*(?<![|>])\|(?!\|)", re.sub(r"[0-9]*>&[0-9]", "", scan)) \
            and "pipefail" not in scan:
        return ["placement: `site submit ... | cmd` hides the submission's exit status (a refusal exits 0, so its pick unit "
                "is never returned). Run it unpiped (its output is short), or start the command with `set -o pipefail;`."]
    for site, project in named_submissions(scan):
        if site == "auto" or site.startswith("-"):
            continue
        verdict = spend_unit(project, site, dry=True)     # spent in problems() once no check refuses the command
        if verdict != "ok":
            return ["placement: submission to '%s' for '%s' — %s. Placement is not the agent's call, and a batch is "
                    "spread over sites by headroom. Run:   site pick %s --jobs <trials> --groups <sweeps> --mem <G>   "
                    "(or: site submit auto %s <script> [-- args]) and submit only what the plan allots to each site "
                    "(--allow-jeanzay: Jean Zay is used like every site that is up)." % (site, project, verdict, project, project)]
    return []


_LOCK = [0]


@contextlib.contextmanager
def _placement_lock():
    """one lock over the placement files (the plan's quota, the reservations, the spent log), so concurrent hooks of
    several agents never lose each other's write; re-entrant within one process."""
    if _LOCK[0]:
        _LOCK[0] += 1
        try:
            yield
        finally:
            _LOCK[0] -= 1
        return
    d = os.path.expanduser("~/.local/share/ccorch/placement")
    os.makedirs(d, exist_ok=True)
    fh = open(os.path.join(d, ".lock"), "a")
    fcntl.flock(fh, fcntl.LOCK_EX)
    _LOCK[0] = 1
    try:
        yield
    finally:
        _LOCK[0] = 0
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()


def _locked(fn):
    def run(*a, **k):
        with _placement_lock():
            return fn(*a, **k)
    return run


def spend_unit(project, site, dry=False):
    with _placement_lock():
        return _spend_unit(project, site, dry)


def _spend_unit(project, site, dry=False):
    f = os.path.join(os.path.expanduser("~/.local/share/ccorch/placement"), "%s.json" % project)
    if not os.path.exists(f):
        return "no placement recorded for this project"
    try:
        d = json.load(open(f))
    except Exception as e:
        return "unreadable placement file: %s" % e
    age = int(time.time()) - int(d.get("ts", 0))
    quota = d.get("quota") or ({d["site"]: 1} if d.get("site") else {})
    if age > PLACEMENT_MAX_AGE:
        return "last `site pick` is %d min old; pick again" % (age // 60)
    left = int(quota.get(site, 0)) - (_held(project, site) if dry else 0)
    if left <= 0:
        have = ", ".join("%s %d" % kv for kv in quota.items() if kv[1] > 0) or "nothing"
        return "no quota left for %r in the last plan (left: %s)" % (site, have)
    if dry:
        return "ok"
    quota[site] = left - 1
    d["quota"] = quota
    json.dump(d, open(f, "w"))
    return "ok"


# ------------------------------------------------------------------ hpo (hpo_guard.sh)
def hpo(cmd):
    if not re.search(r"(^|[;&|(]|\$\()\s*(sbatch|site +submit)([^A-Za-z0-9_]|$)", cmd, re.M):
        return []
    for s in [t for t in re.split(r"[ \t\n]", cmd) if t.endswith(".sh")]:
        path = s if os.path.isfile(s) else os.path.join(REPO, s)
        if not os.path.isfile(path):
            continue
        rel = path[len(REPO) + 1:] if path.startswith(REPO + "/") else path
        if _allowlisted("hpo_grid_allowlist.txt", {path, rel}, "eq"):
            continue
        text = open(path, errors="replace").read()
        if not re.search(r"^#SBATCH\s+--array", text, re.M):
            continue
        hit = [l for l in text.splitlines() if re.search(HP_RE + r"=[\"']?\$", l)][:3]
        if hit:
            return ["hpo: '%s' is a hand-rolled HYPERPARAMETER GRID (an array varying an HP: %s). HP search goes "
                    "through DyHPO, single-fidelity (sweep/generate_sweep.py, then sweep_manager.py submit); arrays "
                    "stay fine for non-HP ablations. If the user explicitly approved this grid: add '%s' to "
                    ".claude/hpo_grid_allowlist.txt." % (rel, " | ".join(h.strip() for h in hit), rel)]
    return []


# ------------------------------------------------------------------ plot (plot_guard.sh, Bash half)
def plot(cmd, cmds):
    if _allowlisted("plot_disable_allowlist.txt", (cmd,), "sub"):
        return []
    if cmds is None:
        runpy = "\n".join(l for l in cmd.splitlines() if "run.py" in l)
        scripts = [t for t in re.split(r"[ \t\n]", cmd) if t.endswith(".sh")] if re.search(
            r"(^|[;&|(]|\$\()\s*(sbatch|site +submit)([^A-Za-z0-9_]|$)", cmd, re.M) else []
    else:
        runpy = "\n".join(" ".join(ws) for ws in cmdparse.runs_runpy(cmds))
        scripts = cmdparse.submitted_scripts(cmds)
    if runpy and OFF_RE.search(runpy):
        return ["plot: this configures a RUN with PLOTTING OFF (run.py invocation). CLAUDE.md: always keep plot: "
                "true; ask what the flag gates before disabling it (allowlist .claude/plot_disable_allowlist.txt "
                "if the user explicitly approved it)."]
    for s in scripts:
        path = s if os.path.isfile(s) else os.path.join(REPO, s)
        if not os.path.isfile(path) or _allowlisted("plot_disable_allowlist.txt", (path,), "sub"):
            continue
        hit = [l for l in open(path, errors="replace").read().splitlines() if OFF_RE.search(l)][:3]
        if hit:
            return ["plot: this configures a RUN with PLOTTING OFF (sbatch %s: %s). CLAUDE.md: always keep plot: "
                    "true (allowlist .claude/plot_disable_allowlist.txt if the user explicitly approved it)."
                    % (s, " | ".join(h.strip() for h in hit))]
    return []


# ------------------------------------------------------------------ design (design_guard.py)
SUBMITS = re.compile(r"sweep_manager\.py\s+submit\b|\bsbatch\b|\bcondor_submit(?:_dag)?\b")
GENERATOR = re.compile(r"generate_\w*sweeps?\w*\.py")
VERDICT = re.compile(r"tools/plan\.py\b[^;&|\n]*\bdesign-(?:pass|fix)\b")
REREAD = re.compile(r"(?:^|[\s;&|('\"])REREAD=['\"]?([A-Za-z0-9_.:,-]+)")


def items_of(toks):
    out = []
    for i, t in enumerate(toks):
        if t == "--item" and i + 1 < len(toks):
            out.append(toks[i + 1])
        elif t.startswith("--item="):
            out.append(t.split("=", 1)[1])
    return [x for part in out for x in part.split(",") if x]


def remote_submits(text):
    if SUBMITS.search(text):
        return True
    return bool(GENERATOR.search(text)) and ("--auto-submit" in text or "--dry-run" not in text)


def submissions(cmd, segs):
    """The item ids each submission in the command names ([] for a submission with none: site refuses it itself)."""
    if segs is None:
        text = cmdparse.scan_text(cmd)
        if re.search(r"\bsite\s+(?:submit|launch\s+add)\b", text) or (
                re.search(r"\bsite\s+run\b", text) and remote_submits(text)):
            return [re.findall(r"--item[=\s]+['\"]?([^\s'\";&|]+)", cmdparse.code_text(cmd))]
        m = re.search(r"scripts/launch_\w+\.sh\s+['\"]?([^\s'\";&|]+)", text)
        return [[m.group(1)]] if m else []
    out = []
    for toks in segs:
        if not toks:
            continue
        if os.path.basename(toks[0]) == "site" and len(toks) > 1:
            rest, verb = toks[1:], toks[1]
            if (verb == "submit" and "--check" not in (rest[:rest.index("--")] if "--" in rest else rest)) or (
                    verb == "launch" and "add" in rest[:2]):
                out.append(items_of(rest))
            elif verb == "run" and "--" in rest:
                k = rest.index("--")
                if remote_submits(" ".join(rest[k + 1:])):
                    out.append(items_of(rest[:k]))
            continue
        i = 1 if os.path.basename(toks[0]) in ("bash", "sh") else 0
        if i < len(toks) and re.search(r"(?:^|/)scripts/launch_\w+\.sh$", toks[i]) and i + 1 < len(toks):
            out.append([toks[i + 1]])
    return out


def gives_verdict(cmd):
    segs = cmdparse.all_segments(cmd)
    if segs is None:
        return bool(VERDICT.search(cmd))
    for seg in segs:
        ws = cmdparse.words(seg)
        if cmdparse.prog(ws) in cmdparse.READERS:
            continue
        k = next((i for i, w in enumerate(ws) if re.search(r"(?:^|/)plan\.py$", w)), None)
        if k is not None and any(w in ("design-pass", "design-fix") for w in ws[k + 1:]):
            return True
        if any(VERDICT.search(x) for x in cmdparse.inline_programs(seg)):
            return True
    return False


def _plan():
    sys.path.insert(0, os.path.join(HERE, "tools"))
    import plan
    return plan


def reread_ok(plan, e, st, runs):
    # any recorded design of the entry that passed covers its eval-only re-reads, not only the latest
    if not runs or not any(x.get("passed_at") for x in e.get("designs") or []):
        return False
    mine = {r for r, _, _ in plan.runs_of(e, st)} | set((e.get("evidence") or {}).get("runs") or [])
    ids = [i for r in runs for i in r.split(",") if i]    # REREAD=<id>,<id>; short ids lack the site prefix
    return all(any(m == i or m.endswith("-" + i) for m in mine) for i in ids)


def design(cmd, inp, subs):
    if gives_verdict(cmd) and inp.get("agent_type") != "design-reviewer":
        return ["design: plan design-pass and design-fix are the design reviewer's verdict; only the design-reviewer "
                "subagent runs them (this call comes from %s). Launch it (Agent tool, subagent_type design-reviewer) on "
                "the entry." % (inp.get("agent_type") or "the main session")]
    if not subs:
        return []
    try:
        plan = _plan()
        d, st = plan.load()
        ids = {e["id"]: e for e in d["entries"]}
        bad = []
        rereads = REREAD.findall(cmdparse.code_text(cmd))
        for x in sorted({x for s in subs for x in s if x != "*"}):
            if x in ids and not plan.design_fresh(ids[x]) and not reread_ok(plan, ids[x], st, rereads):
                last = plan.last_design(ids[x])
                old = last and plan.now() - plan.parse(last["at"]) > plan.dt.timedelta(hours=plan.DESIGN_H)
                bad.append("%s (%s)" % (x, "no design recorded" if not last else
                                        "last design recorded %s, more than %d h ago" % (last["at"][:16], plan.DESIGN_H)
                                        if old else "the design recorded %s %s" % (last["at"][:16], (
                                            "was sent back by the design reviewer: " + last.get("fix", "")
                                            if last.get("fix_at") else "waits for the design reviewer's verdict"))))
        hours = plan.DESIGN_H
    except BaseException as ex:                    # plan.py exits through sys.exit on a broken plan
        return ["design: could not check this submission's design (%s: %s). Fix the plan, then submit again."
                % (type(ex).__name__, ex)]
    if not bad:
        return []
    return ["design: a job for a plan entry needs its design recorded within %d h and passed by the design reviewer; "
            "missing for %s.\nIf the design is recorded, run the design-reviewer subagent on it (Agent tool, "
            "subagent_type design-reviewer, naming the entry); it runs plan design-pass on PASS. An eval-only re-read "
            "of a run of the entry under its passed design carries REREAD=<run id>. Otherwise record it first, every "
            "field (the check says how it was verified, on existing data, that the measure moves with the tested "
            "change; a design whose check fails is not run):\n  python3 tools/plan.py design <entry> --question "
            "\"<what the job answers>\" --prior \"<prior work found, or none found + terms>\" --measure \"<the number that answers it>\" --check \"<how it was seen to move "
            "with the change, on which data>\" --fixed \"<what is held fixed>\" --control \"<the matched control>\" "
            "--seeds \"<seeds>\" --outcome \"<what yes and what no look like>\" --sources \"<each threshold <- its source>\"\nthen submit again." % (hours, ", ".join(bad))]


# ------------------------------------------------------------------ decided (guardrails C3)
def _design_allows(item, key):
    """The entry's latest passed design names the key: the departure was designed and reviewed (an ablation, a
    decision allowing it), not inherited unseen."""
    try:
        plan = _plan()
        e = {x["id"]: x for x in plan.load()[0]["entries"]}.get(item)
        x = e and plan.design_fresh(e)
    except BaseException:
        return False
    # an undotted key (model, ema) is a common word: the design must set it (model=lloca, ema: true)
    pat = r"(?<![\w.])%s\b" % re.escape(key) if "." in key else r"(?<![\w.])%s\s*[=:]" % re.escape(key)
    return bool(re.search(pat, " ".join(str(v) for v in (x or {}).values())))


def _run_text(text, args):
    """What one run of a job script passes to run.py: a launcher with a `case "$ARM" in` dispatch gives its arm's branch
    (the first job argument), the arrays it names ("${NAME[@]}", two levels) and the lines outside the case that call
    run.py; an arm not found gives '' (never refused on a guess); any other script, all of it."""
    pos = [a for a in args if not a.startswith("-")]
    if "base=defaults" in args and "KEEP+=" in text:   # job_datasaving_parent.sh keeps only data.eval_subsample of a case's FIX
        text = re.sub(r"^(\s*FIX=\()([^)]+)\)", lambda m: m.group(1) + " ".join(
            t for t in m.group(2).split() if t.startswith("data.eval_subsample=")) + ")", text, flags=re.M)
        text = re.sub(r"^\s*if \[\[ .*training\.scheduler=WSD.*$", "", text, flags=re.M)   # the script's test for WSD, not a setting
    if 'MODE="$4"' in text and len(pos) > 3:   # mode branches (`if [ "$MODE" = X ]; then` .. same-indent `fi`) of other modes
        text = re.sub(r'^( *)if \[ "\$MODE" = (\w+) \]; then\n.*?^\1fi\n',
                      lambda m: m.group(0) if m.group(2) == pos[3] else "", text, flags=re.M | re.S)
    if not re.search(r'^case "\$ARM" in\s*$', text, re.M):
        return text
    arm = next((a for a in args if not a.startswith("-")), None)
    branch = _arm_branch(text, arm) if arm else ""
    if not branch:
        return ""
    parts = [branch] + [l for l in text.split('case "$ARM" in')[0].splitlines() + text.split("esac", 1)[-1].splitlines()
                        if "run.py" in l]
    for _ in range(2):
        for name in set(re.findall(r"\$\{(\w+)\[@\]\}", "\n".join(parts))):
            m = re.search(r"^\s*%s=\((.*?)\)\s*$" % name, text, re.M | re.S)
            if m and m.group(0) not in parts:
                parts.append(m.group(0))
    return "\n".join(parts)


# ------------------------------------------------------------------ interactive (Joaquin 2026-12-03)
# "How long can it take to do a simple evaluation, use an interactive session, how many times do I have to say this?"
# An eval-only submission (REREAD= set, or a script named for eval, score or zero_shot: job_eval_delta*.sh,
# job_zero_shot_parent.sh, ...) under 1 GPU-h in all goes to the site's interactive partition (`site submit
# --interactive`) whenever that partition has the GPUs free now (`site pick --hours` offers it then, D589); a CPU
# eval goes as a batch or `site run --job` CPU job only when no interactive GPU is free. Replay: FA-ccin2p3-a8581dec.
# Only a site with an interactive_partition (CC) is read: an eval reads runs on its own site.
EVAL_NAME = re.compile(r"(?:^|/)[^/\s]*(?:eval|score|zero_shot)[^/\s]*\.(?:sh|py)$")
INTERACTIVE_MAX_GPUH = 1.0


def interactive_free(site):
    """Free GPUs now on `site`'s interactive partition, 0 when it has none or cannot be read; SUBMIT_INTERACTIVE_FREE
    ("ccin2p3=2,...") stands in for the read in tests."""
    fake = os.environ.get("SUBMIT_INTERACTIVE_FREE")
    if fake is not None:
        return dict((k, int(v)) for k, v in (p.split("=") for p in fake.split(",") if "=" in p)).get(site, 0)
    if os.environ.get("SUBMIT_TEST") == "1":
        return 0            # a test never reads a cluster
    try:
        import importlib.machinery, shutil
        st = importlib.machinery.SourceFileLoader("site_tool", shutil.which("site")).load_module()
        sc = st.site_of(site)
        return st.interactive_free(sc) if sc.get("interactive_partition") and sc.get("scheduler") == "slurm" else 0
    except Exception:
        return 0            # not readable: the interactive partition is not offered


def interactive_check(cmd, segs):
    out, evals, gpu_h, cpu_runs = [], [], 0.0, []
    reread = bool(REREAD.search(cmdparse.code_text(cmd)))
    for toks in segs or []:
        if toks[:2] == ["site", "submit"]:
            s = site_submits([toks])
            if not s:
                continue
            site, project, script, item, est, _ = s[0]
            if "--interactive" in (toks[:toks.index("--")] if "--" in toks else toks):
                continue
            if reread or EVAL_NAME.search(script):
                evals.append((site, script, asks_gpu(script)))
                gpu_h += max(est or 0.0, 0.0) if asks_gpu(script) else 0.0
        elif toks[:2] == ["site", "run"] and "--job" in toks and "--" in toks:
            head, body = toks[2:toks.index("--")], toks[toks.index("--") + 1:]
            pos = [t for t in head if not t.startswith("-")]
            if pos and (reread or any(EVAL_NAME.search(t) for t in body)):
                cpu_runs.append(pos[0])
    if gpu_h >= INTERACTIVE_MAX_GPUH:
        return out
    seen, need = {}, {}
    for site, script, gpu in evals:   # each job takes one GPU slot there, a CPU eval included (--interactive)
        s = "ccin2p3" if site == "auto" else site
        need[s] = need.get(s, 0) + 1
    for site, script, gpu in evals:
        for s in (["ccin2p3"] if site == "auto" else [site]):
            free = seen.setdefault(s, interactive_free(s))
            if free >= need[s]:   # site pick offers the partition only when it holds the whole batch (interactive_pick)
                out.append("interactive: `site submit %s ... %s` is an eval-only job (%s, %.2f GPU-h in all, under %g) and "
                           "%s's interactive partition has %d free GPU%s now: submit it with --interactive (Joaquin "
                           "2026-12-03: \"use an interactive session, how many times do I have to say this?\")%s"
                           % (site, script, "REREAD" if reread else "an eval script", gpu_h, INTERACTIVE_MAX_GPUH, s,
                              free, "s" if free != 1 else "", "" if gpu else
                              "; a CPU eval goes as a CPU job only when no interactive GPU is free"))
                break
    for site in cpu_runs:
        free = seen.setdefault(site, interactive_free(site))
        if free >= cpu_runs.count(site):
            out.append("interactive: `site run --job %s` runs an eval on CPU while %s's interactive partition has %d "
                       "free GPU%s: submit its job script with `site submit %s FA <job.sh> --interactive` (Joaquin "
                       "2026-12-03: \"use an interactive session\")" % (site, site, free, "s" if free != 1 else "", site))
    return out


def decided_check(cmd, segs):
    """A run.py override in the command or a submitted job script that sets a key of config/decided.yaml to another
    value, unless the item's passed design names the key (backups/review_2026-12-03.txt, mechanism C)."""
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import decided
    jobs = []
    for toks in segs or []:
        if not toks or os.path.basename(toks[0]) != "site" or toks[1:2] != ["submit"] or "--check" in toks:
            continue
        script, args, _hdr = _submit_parts(toks)
        if script and os.path.isfile(_path(script)):
            text = _run_text(open(_path(script), errors="replace").read(), args)
            jobs.append(((items_of(toks[2:]) or [None])[-1], text))
    for toks in segs or []:
        if toks and os.path.basename(toks[0]) == "site" and toks[1:2] == ["run"] and "--" in toks:
            jobs.append(((items_of(toks[2:toks.index("--")]) or [None])[-1], " ".join(toks[toks.index("--") + 1:])))
    out = []
    for item, text in jobs:
        bad = [f for f in decided.departures(decided.overrides(text)) if not _design_allows(item, f.split("=")[0].split()[0])]
        if bad:
            out.append("decided: %s; set the decided value, or name the key and why it departs (the decision or the "
                       "ablation) in the entry's design and have it passed" % "; ".join(bad))
    return out


# ------------------------------------------------------------------ launch path (Joaquin 2026-12-04)
# "How are you still having wrong config path errors, are you fucking stupid? do you not know how to send a job?"
# job_step_profile.sh got new launch code (c90b4c05e) and went straight to GPU job FA-ccin2p3-fb3d734e: all 16 runs
# failed on a doubled path. A GPU submission of a job script whose file changed in a commit after the last COMPLETED run
# of it (CPU check or GPU run: either exercised the launch path end to end) is refused. A run counts when its commit
# descends from the script's last change.
def _git(*args):
    r = __import__("subprocess").run(["git", "-C", REPO] + list(args), capture_output=True, text=True, timeout=30)
    return r.returncode, r.stdout.strip()


def _ccj_checks(project, rel):
    """Commits of passed `site run --job` checks of this script (site appends them to ccj_checks.jsonl beside runs.db)."""
    try:
        recs = [json.loads(l) for l in open(os.path.join(os.path.dirname(RUNS_DB), "ccj_checks.jsonl")) if l.strip()]
    except (OSError, ValueError):
        return []
    return [r["commit"] for r in recs if r.get("project") == project and r.get("exit") == 0 and r.get("commit")
            and rel in r.get("command", "")]


def launch_check(cmd, segs, rev="HEAD"):
    out = []
    for site, project, script, item, est, _ in site_submits(segs):
        p = _path(script)
        if est == 0 or not os.path.isfile(p) or not asks_gpu(script):   # est 0 is the CPU check itself
            continue
        rel = os.path.relpath(os.path.realpath(p), os.path.realpath(REPO))
        if rel.startswith(".."):
            continue   # not a script of this repo
        rc, last = _git("log", "-1", "--format=%H", rev, "--", rel)
        if rc or not last:
            continue
        try:
            c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True, timeout=10)
            shas = [r[0] for r in c.execute("SELECT commit_sha FROM runs WHERE job=? AND state='COMPLETED'", (rel,)) if r[0]]
            c.close()
        except sqlite3.Error:
            continue        # registry unreadable: not refused on a guess (as _registry)
        shas += _ccj_checks(project, rel)
        if not any(_git("merge-base", "--is-ancestor", last, s)[0] == 0 for s in shas):
            out.append("launch: `site submit %s %s %s` goes to a GPU but the script changed in %s after its last completed "
                       "run (none recorded: a CPU run of it with --est-gpu-hours 0, or config composition, model build "
                       "and a forward/backward pass on a few events as `site run --job`); check it on CPU first "
                       "(Joaquin 2026-12-04: \"do you not know how to send a job?\")" % (site, project, script, last[:9]))
    return out


# ------------------------------------------------------------------ budget (new)
SUBMIT_VALUED = {"--branch", "--note", "--est-gpu-hours", "--hdr", "--env", "--item", "--expect"}


def site_submits(segs):
    """(site, project, script, item, est or None, allow_jeanzay) of every `site submit` that submits (not --check),
    its arguments read as site's own parser reads them (valued options take the next token, dashes or not)."""
    out = []
    for toks in segs or []:
        if not toks or os.path.basename(toks[0]) != "site" or toks[1:2] != ["submit"]:
            continue
        rest = cmdparse.strip_redirs(toks[2:])
        if "--" in rest:
            rest = rest[:rest.index("--")]
        pos, opts, k = [], {}, 0
        while k < len(rest):
            t = rest[k]
            name, eq, val = t.partition("=")
            if t.startswith("--") and name in SUBMIT_VALUED:
                if not eq:
                    val = rest[k + 1] if k + 1 < len(rest) else ""
                    k += 1
                opts.setdefault(name, []).append(val)
            elif t.startswith("-"):
                opts.setdefault(name, []).append(True)
            else:
                pos.append(t)
            k += 1
        if len(pos) < 3 or "--check" in opts or "--help" in opts or "-h" in opts:
            continue
        est = None
        if "--est-gpu-hours" in opts:
            try:
                est = float(opts["--est-gpu-hours"][-1])
            except ValueError:
                est = -1.0
        item = (opts.get("--item") or [None])[-1]
        out.append((pos[0], pos[1], pos[2], item, est, "--allow-jeanzay" in opts))
    return out


def asks_gpu(script):
    p = _path(script)
    try:
        return bool(GPU_ASK.search(open(p, errors="replace").read()))
    except OSError:
        return True                 # unreadable here: counted as a GPU job (the site refuses a missing script anyway)


REPEAT = re.compile(r"^SEQ:(\d+):(\d+)$|^\{(\d+)\.\.(\d+)\}$")
SEQ_PIPE = re.compile(r"\bseq\s+(?:(\d+)\s+)?(\d+)\s*\|\s*(?:xargs|parallel)\b")


def _words_count(words):
    """passes of a `for x in WORDS` list: literal words count one each, `$(seq N)`, `$(seq A B)` and {A..B} their
    range; anything else (a variable, a glob, another substitution) cannot be read: None."""
    n = 0
    for w in words:
        m = REPEAT.match(w)
        if m:
            n += (int(m.group(2)) - int(m.group(1)) + 1) if m.group(2) else int(m.group(4)) - int(m.group(3)) + 1
        elif re.search(r"[$*?`\[]", w) or w.startswith("{"):
            return None
        else:
            n += 1
    return n


def submit_multipliers(cmd):
    """[passes] for each `site submit` of the command, in order: the product of the loops that enclose it (for over a
    word list, $(seq ...), {A..B}; `seq N | xargs/parallel`); None when an enclosing loop's count cannot be read
    (while, until, a variable list, xargs over anything else). Read on the code with quoted strings blanked, so a
    --note that says "for" or "parallel" is no loop."""
    text = cmdparse.blank_quotes(cmdparse.strip_comments(cmdparse.code_text(cmd)))
    text = re.sub(r"\$\(\s*seq\s+(\d+)(?:\s+(\d+))?\s*\)",
                  lambda m: "SEQ:%s:%s" % ((m.group(1), m.group(2)) if m.group(2) else ("1", m.group(1))), text)
    toks = [t for t in re.split(r"[ \t]+", re.sub(r"([;\n|&()])", r" \1 ", text)) if t]
    stack, mults, start = [], [], True
    for k, t in enumerate(toks):
        if t in (";", "\n", "&", "&&", "|", "||", "(", ")"):
            start = True
            continue
        if start and t == "for":
            if k + 2 < len(toks) and toks[k + 2] == "in":
                words = []
                for w in toks[k + 3:]:
                    if w in (";", "\n", "do"):
                        break
                    words.append(w)
                stack.append(_words_count(words))
            else:                                   # for ((...)), or `for x` over "$@": a count it cannot read
                stack.append(None)
        elif start and t in ("while", "until"):
            stack.append(None)
        elif start and t == "done" and stack:
            stack.pop()
        elif t == "site" and toks[k + 1:k + 2] == ["submit"]:
            seg = " ".join(toks[max(0, k - 12):k])
            piped = None
            if re.search(r"\b(?:xargs|parallel)\b", seg):
                m = SEQ_PIPE.search(" ".join(toks[:k]))
                piped = (int(m.group(2)) - int(m.group(1) or 1) + 1) if m else None
                stack_here = stack + [piped]
            else:
                stack_here = stack
            m = 1
            for c in stack_here:
                m = None if (m is None or c is None) else m * c
            mults.append(m)
        start = t in ("do", "then", "else", "{") or (start and re.match(r"^[A-Za-z_]\w*=", t) is not None)
    return mults


def _registry(project, item):
    """(GPU-h of the item's submissions in the window, of them on Jean Zay, the item's recorded cost or None)."""
    recent = recent_jz = 0.0
    covered = None
    try:
        c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True, timeout=10)
        for s, h in c.execute("SELECT site, est_gpu_hours FROM runs WHERE project=? AND item IS ? AND submitted >= ? "
                              "AND NOT (state = 'CANCELLED' AND running_seen IS NULL)",
                              (project, item, int(time.time()) - BUDGET_WINDOW_S)):
            recent += h or 0.0
            recent_jz += (h or 0.0) if s == "jeanzay" else 0.0
        r = c.execute("SELECT est_gpu_hours FROM items WHERE project=? AND id=?", (project, item)).fetchone()
        covered = r[0] if r else None
        c.close()
    except sqlite3.Error:
        pass
    return recent, recent_jz, covered


def budget(cmd, segs):
    """Everything the command submits counts together with the item's last 60 min: several `site submit` in one
    command are summed, and one inside a loop counts once per pass (`seq N` / {A..B}; a loop whose count cannot be
    read is refused unless the item's recorded cost covers a pass on top of the window... it cannot, so it is refused
    with the reason). Not seen here: submissions made inside a script (scripts/launch_*.sh) or by sweep_manager on a
    site; the site's submission gate counts those (site_gate.py)."""
    out = []
    if segs is None:
        if re.search(r"\bsite\s+submit\b", cmdparse.scan_text(cmd)):
            return ["budget: a `site submit` in a command that cannot be read; run it on its own line"]
        return []
    mults = submit_multipliers(cmd)
    totals = {}                                         # (project, item) -> [GPU-h, on Jean Zay]
    subs = site_submits(segs)
    if len(mults) != len(subs):          # a submit the plain reading cannot place (inside sh -c, a substitution)
        loopy = re.search(r"(?:^|[;&|(\s])(?:for|while|until)\s|\bxargs\b|\bparallel\b",
                          cmdparse.scan_text(cmd))          # the inner programs of sh -c / eval included
        mults = [None if loopy else 1] * len(subs)
    for (site, project, script, item, est, allow_jz), n in zip(subs, mults):
        if not asks_gpu(script):
            continue
        if est is None or est < 0:
            out.append("budget: `site submit %s %s %s` asks for a GPU: pass --est-gpu-hours H (wall time x GPUs; "
                       "CLAUDE.md, What you may do: GPU budget)" % (site, project, script))
            continue
        if n is None:
            out.append("budget: a GPU `site submit` inside a loop whose count is not readable (seq N or {A..B}): "
                       "the total cannot be summed; write the count out")
            continue
        jz = site == "jeanzay" or (site == "auto" and allow_jz)
        t = totals.setdefault((project, item), [0.0, 0.0, False])
        t[0] += est * n
        t[1] += est * n if jz else 0.0
        t[2] = t[2] or jz
    for (project, item), (here, here_jz, jz) in sorted(totals.items(), key=str):
        recent, recent_jz, covered = _registry(project, item)
        total, total_jz = recent + here, recent_jz + here_jz
        over = []
        if total > BUDGET_GPU_H:
            over.append("%.1f GPU-h for item %s in the last 60 min with this command (limit %g)" % (total, item,
                                                                                               BUDGET_GPU_H))
        if over and not (covered is not None and covered >= total):
            out.append("budget: %s, and the item's recorded cost (%s) does not cover it. Above the budget a decision "
                       "in force must cover it (its cost, or it names the work and the total stays under 100 GPU-h, D536), "
                       "else the user confirms first (CLAUDE.md, What you may do: GPU budget); record the covered total with `site item set %s %s "
                       "--est-gpu-hours <approved total>`." % ("; ".join(over), "none" if covered is None else
                                                                 "%g GPU-h" % covered, project, item))
    return out


# ------------------------------------------------------------------ data (new, E3072)
# A training arm whose recipe's pools are not on the site fails in init_data (require_cache) after its queue wait; the
# mixture arms of 2026-10-30 went out so (FA-ccin2p3-c6d1c5ff). Every `site submit <site> FA <script> -- <arm> ...` of a
# script that picks its training recipe by arm (`TRAIN=` set before and inside a `case "$ARM" in`), and every recipe
# named in the job's arguments, is checked on that site with tools/check_site_data.py (pools prebuilt, sidecars) before
# it goes; a pass is remembered DATA_OK_S. A submission chained after the job that builds the pools passes without the
# read: --hdr=--dependency=afterok:<id>[:<id>] naming a registry run of a prebuild script (job_catalog_v4_regen.sh,
# prebuild_*.sh) on that site, not failed or cancelled, whose --note names the recipe's file name.
DATA_OK_S = 6 * 3600
DATA_CACHE = os.environ.get("SUBMIT_DATA_CACHE") or os.path.expanduser("~/.local/share/ccorch/placement/site_data_ok.json")
PREBUILD_JOB = re.compile(r"(?:^|/)(?:job_catalog_v4_regen|prebuild_\w+)\.sh$")
PARAM_ASSIGN = re.compile(r"(?:^|[\s;])([A-Z_][A-Z0-9_]*)=(\$\{[A-Za-z_][A-Za-z0-9_]*[#%]{1,2}[^}$`()]*\})(?=[\s;]|$)")


def _submit_parts(toks):
    """(script, job args after `--`, the --hdr values) of one `site submit` segment."""
    rest = cmdparse.strip_redirs(toks[2:])
    args = rest[rest.index("--") + 1:] if "--" in rest else []
    head = rest[:rest.index("--")] if "--" in rest else rest
    hdr, pos, k = [], [], 0
    while k < len(head):
        t = head[k]
        name, eq, val = t.partition("=")
        if t.startswith("--") and name in SUBMIT_VALUED:
            if not eq:
                val = head[k + 1] if k + 1 < len(head) else ""
                k += 1
            if name == "--hdr":
                hdr.append(val)
        elif not t.startswith("-"):
            pos.append(t)
        k += 1
    return (pos[2] if len(pos) > 2 else None), args, hdr


def arm_recipe(script_text, arm):
    """The training recipe a job script picks for `arm`: the last TRAIN= of the `case "$ARM" in` branch whose patterns
    match it, else the TRAIN= set before the case; $PROJECT_DIR read as the repo, parameter expansions of the branch
    (SH=${ARM#...}) evaluated; None when the script picks no recipe by arm."""
    import fnmatch, subprocess
    lines = script_text.splitlines()
    start = next((i for i, l in enumerate(lines) if re.match(r'^case "\$ARM" in\s*$', l)), None)
    if start is None:
        return None
    default = None
    for l in lines[:start]:
        m = re.match(r'^TRAIN="([^"]+)"', l)
        if m:
            default = m.group(1)
    branch, inside = [], False
    for l in lines[start + 1:]:
        if re.match(r"^esac\b", l):
            break
        m = re.match(r"^    ([^\s()#][^()]*)\)", l)         # a top-level pattern line (4-space indent)
        if m:
            pats = [p.strip() for p in m.group(1).split("|")]
            if inside:
                break
            inside = any(fnmatch.fnmatchcase(arm, p) for p in pats)
        if inside:
            branch.append(l)
    text = "\n".join(branch)
    trains = re.findall(r'\bTRAIN="([^"]+)"', text)
    train = trains[-1] if trains else default
    if not train:
        return None
    assigns = PARAM_ASSIGN.findall(text)
    env = {"ARM": arm}
    if assigns and re.search(r"\$\{?(%s)\b" % "|".join(n for n, _ in assigns), train):
        prog = "; ".join("%s=%s" % (n, v) for n, v in assigns) + "; " + "; ".join(
            'printf "%%s=%%s\\n" %s "$%s"' % (n, n) for n, _ in assigns)
        out = subprocess.run(["bash", "--norc", "--noprofile", "-c", prog], env={"ARM": arm, "PATH": "/usr/bin:/bin"},
                             capture_output=True, text=True, timeout=10).stdout
        env.update(dict(l.split("=", 1) for l in out.splitlines() if "=" in l))
    for n, v in sorted(env.items(), key=lambda kv: -len(kv[0])):
        train = train.replace("${%s}" % n, v).replace("$%s" % n, v)
    for root in ("${PROJECT_DIR}/", "$PROJECT_DIR/"):
        if train.startswith(root):
            train = train[len(root):]
    return train


def _dependency_ids(hdr):
    out = []
    for h in hdr:
        m = re.match(r"^--dependency=(?:afterok|afterany):([0-9:]+)$", h)
        if m:
            out += [x for x in m.group(1).split(":") if x]
    return out


def _built_by(site, recipe, deps):
    """a dependency is a registry prebuild run on `site`, not failed or cancelled, whose note names the recipe file."""
    if not deps:
        return False
    try:
        c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True, timeout=10)
        rows = c.execute("SELECT job, state, note FROM runs WHERE project='FA' AND site=? AND sched_id IN (%s)"
                         % ",".join("?" * len(deps)), [site] + deps).fetchall()
        c.close()
    except sqlite3.Error:
        return False
    name = os.path.basename(recipe)
    return any(PREBUILD_JOB.search(job or "") and (state or "") not in ("FAILED", "CANCELLED", "TIMEOUT")
               and name in (note or "") for job, state, note in rows)


def _site_data_ok(site, recipe):
    """(ok, what the site said): tools/check_site_data.py <recipe> on the site; passes are remembered DATA_OK_S."""
    import subprocess
    key = "%s:%s:alphas" % (site, recipe)
    try:
        cache = json.load(open(DATA_CACHE))
    except (OSError, ValueError):
        cache = {}
    if time.time() - cache.get(key, 0) < DATA_OK_S:
        return True, "passed within %d h" % (DATA_OK_S // 3600)
    try:
        p = subprocess.run(["site", "run", site, "FA", "--", "python", "tools/check_site_data.py", "--alphas", recipe],
                           capture_output=True, text=True, timeout=100)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, "the read on %s did not finish (%s)" % (site, type(e).__name__)
    said = [l.strip() for l in (p.stdout + p.stderr).splitlines()
            if l.strip().startswith((os.path.basename(recipe) + ":", "env:"))]
    if p.returncode == 0:
        cache[key] = time.time()
        try:
            os.makedirs(os.path.dirname(DATA_CACHE), exist_ok=True)
            json.dump(cache, open(DATA_CACHE, "w"))
        except OSError:
            pass
        return True, " ".join(said)
    return False, " ".join(said) or (p.stdout + p.stderr).strip()[-300:]


def data(segs):
    if os.environ.get("SUBMIT_TEST") == "1" and "data" not in (os.environ.get("SUBMIT_ONLY") or "").split(","):
        return []                       # the replay tests never read a site (tests/test_submit_data_check.py covers it)
    out = []
    for toks in segs or []:
        if not toks or os.path.basename(toks[0]) != "site" or toks[1:2] != ["submit"]:
            continue
        rest = toks[2:]
        if "--check" in rest or "--help" in rest or "-h" in rest:
            continue
        script, args, hdr = _submit_parts(toks)
        pos = [t for t in cmdparse.strip_redirs(rest[:rest.index("--")] if "--" in rest else rest)
               if not t.startswith("-")]
        if not script or len(pos) < 2 or pos[1] != "FA" or PREBUILD_JOB.search(script):  # a prebuild job is what builds the pools
            continue
        site = pos[0]
        recipes = [a for a in args if re.match(r"^(?:\$PROJECT_DIR/)?recipes/[\w./-]+\.ya?ml$", a)]
        try:
            text = open(_path(script), errors="replace").read()
        except OSError:
            text = ""
        # mode eval trains nothing, so the arm's train pools are not read (but a SIGMA_FROM arm runs a sigma stage on them)
        evals = os.path.basename(script) == "job_catalog_v3_short.sh" and args[1:2] == ["eval"] \
            and "SIGMA_FROM" not in _arm_branch(text, args[0])
        if args and not evals and re.search(r"^TRAIN=", text, re.M):
            r = arm_recipe(text, args[0])
            if r:
                recipes.append(r)
        for r in dict.fromkeys(recipes):
            if site == "auto":
                out.append("data: `site submit auto` of a job that trains on %s: name the site `site pick` gave, so "
                           "its pools can be checked there" % r)
                continue
            if _built_by(site, r, _dependency_ids(hdr)):
                continue
            ok, said = _site_data_ok(site, r)
            if not ok:
                out.append("data: %s trains on %s, whose pools are not all on %s (tools/check_site_data.py: %s). "
                           "Prebuild them first and chain the job on that build: --hdr=--dependency=afterok:<slurm id> "
                           "of a prebuild run (scripts/job_catalog_v4_regen.sh, prebuild_*.sh) on %s whose --note "
                           "names %s." % (args[0] if args else script, r, site, said, site, os.path.basename(r)))
    return out


# ------------------------------------------------------------------ rundir (2026-11-20)
def _parent_out(args):
    """scripts/job_datasaving_parent.sh <which> [... tag=<name>]: its run dir runs/data_saving/dsave_parent_<which>[_<tag>]."""
    if not args:
        return None
    tag = [a[4:] for a in args if a.startswith("tag=")]
    return "runs/data_saving/dsave_parent_%s%s" % (args[0], "_" + tag[-1] if tag else "")


RUNDIR_OF = {"job_datasaving_parent.sh": _parent_out}    # scripts whose run refuses an existing run dir at start


def _site_path_exists(site, path):
    """True / False from `test -e` on the site, None when the read did not finish."""
    import subprocess
    try:
        p = subprocess.run(["site", "run", site, "FA", "--", "test -e %s && echo RUNDIR_EXISTS || echo RUNDIR_FREE"
                            % shlex.quote(path)], capture_output=True, text=True, timeout=100)
    except (OSError, subprocess.TimeoutExpired):
        return None
    out = {l.strip() for l in (p.stdout + p.stderr).splitlines()}    # whole lines: `site run` echoes the command
    return True if "RUNDIR_EXISTS" in out else False if "RUNDIR_FREE" in out else None


def rundir(segs):
    """A job whose run refuses an existing run dir (BaseExperiment._init_directory), submitted with a tag whose dir
    is already on the site: refused before it is queued (FA-lxplus-a74362e3 died at start on 2026-11-20)."""
    if os.environ.get("SUBMIT_TEST") == "1" and "rundir" not in (os.environ.get("SUBMIT_ONLY") or "").split(","):
        return []
    out = []
    for toks in segs or []:
        if not toks or os.path.basename(toks[0]) != "site" or toks[1:2] != ["submit"]:
            continue
        rest = toks[2:]
        if "--check" in rest or "--help" in rest or "-h" in rest:
            continue
        script, args, _ = _submit_parts(toks)
        pos = [t for t in cmdparse.strip_redirs(rest[:rest.index("--")] if "--" in rest else rest)
               if not t.startswith("-")]
        f = RUNDIR_OF.get(os.path.basename(script or ""))
        if not f or len(pos) < 2 or pos[1] != "FA" or not f(args):
            continue
        site, d = pos[0], f(args)
        if site == "auto":
            out.append("rundir: `site submit auto` of %s: name the site `site pick` gave, so %s can be checked "
                       "there" % (script, d))
            continue
        ex = _site_path_exists(site, d)
        if ex:
            out.append("rundir: %s already exists on %s and the run would abort at start (_init_directory): "
                       "give the job a new tag=<name>" % (d, site))
        elif ex is None:
            out.append("rundir: could not read whether %s exists on %s; retry" % (d, site))
    return out


# ------------------------------------------------------------------ epoch (2026-11-06)
def _submit_env(toks):
    """{K: V} of the `--env K=V` options of one `site submit` segment."""
    rest = cmdparse.strip_redirs(toks[2:])
    rest = rest[:rest.index("--")] if "--" in rest else rest
    env, k = {}, 0
    while k < len(rest):
        t = rest[k]
        v = None
        if t == "--env" and k + 1 < len(rest):
            v, k = rest[k + 1], k + 1
        elif t.startswith("--env="):
            v = t[6:]
        if v and "=" in v:
            env[v.partition("=")[0]] = v.partition("=")[2]
        k += 1
    return env


def _arm_branch(script_text, arm):
    """the text of the `case "$ARM" in` branch whose patterns match `arm` (as arm_recipe picks it), else ''."""
    import fnmatch
    lines = script_text.splitlines()
    start = next((i for i, l in enumerate(lines) if re.match(r'^case "\$ARM" in\s*$', l)), None)
    if start is None:
        return ""
    branch, inside = [], False
    for l in lines[start + 1:]:
        if re.match(r"^esac\b", l):
            break
        m = re.match(r"^    ([^\s()#][^()]*)\)", l)
        if m:
            if inside:
                break
            inside = any(fnmatch.fnmatchcase(arm, q.strip()) for q in m.group(1).split("|"))
        if inside:
            branch.append(l)
    return "\n".join(branch)


def epoch_count(script_text, arm, env, repo=None):
    """(epochs, steps, batch, train events) of a job_catalog_v3_short-style training job, read the way its script and
    config resolve them: steps = the arm's ITERS_FIXED (LONG_FACTOR x 4264, or GROW_K, under the LONG_* block),
    batch = training.batchsize (the script's override, else config/amplitudes.yaml, else config/default.yaml),
    train events = sum over the arm's recipe pools of min(n_train, data.train_subsample) (null in the LONG block: the
    whole set). None when it cannot be read from the repo (a recipe under $SCRATCH, no fixed steps). Gradient
    accumulation and validate_frac are not applied."""
    import yaml
    repo = repo or REPO
    m = re.findall(r"\bITERS_FIXED=(\d+)", _arm_branch(script_text, arm))
    steps = int(m[-1]) if m else None
    sub = re.search(r"data\.train_subsample=(\w+)", script_text)
    sub = sub.group(1) if sub else "null"
    long_ = re.search(r"^if \[ -n \"\$LONG_HEADS\$LONG_FACTOR\$LONG_LR\" \]", script_text, re.M) and \
        any(env.get(k) for k in ("LONG_HEADS", "LONG_FACTOR", "LONG_LR"))
    if long_:
        lf = re.search(r"ITERS=\$\(\(\s*(\d+)\s*\*\s*LF\s*\)\)", script_text)
        steps = int(lf.group(1)) * int(env.get("LONG_FACTOR") or 1) if lf else None
        if env.get("GROW_K"):
            steps = int(env["GROW_K"])
        lsub = re.search(r"if \[ -n \"\$LONG_HEADS.*?data\.train_subsample=(\w+)", script_text, re.S)
        sub = lsub.group(1) if lsub else sub
    if steps is None:
        return None
    recipe = arm_recipe(script_text, arm)
    if not recipe or "$" in recipe:
        return None
    try:
        procs = yaml.safe_load(open(os.path.join(repo, recipe)))["processes"]
    except (OSError, KeyError, TypeError, ValueError):
        return None
    cap = None if sub in ("null", "None", "") else int(float(sub))
    total = sum(min(int(q.get("n_train") or 0), cap) if cap else int(q.get("n_train") or 0) for q in procs)
    batch = None
    bm = re.search(r"training\.batchsize=(\d+)", script_text)
    if bm:
        batch = int(bm.group(1))
    for cfg in ("amplitudes.yaml", "default.yaml") if batch is None else ():
        try:
            batch = (yaml.safe_load(open(os.path.join(repo, "config", cfg))).get("training") or {}).get("batchsize")
        except (OSError, ValueError):
            batch = None
        if batch:
            break
    if not batch or not total:
        return None
    return steps * batch / total, steps, int(batch), total


def epoch(segs):
    """A training job whose steps x batch size is below its training set (under one epoch) is refused unless its env
    carries SUBEPOCH_OK=1 (`--env SUBEPOCH_OK=1`)."""
    out = []
    for toks in segs or []:
        if not toks or os.path.basename(toks[0]) != "site" or toks[1:2] != ["submit"]:
            continue
        rest = toks[2:]
        if "--check" in rest or "--help" in rest or "-h" in rest:
            continue
        script, args, hdr = _submit_parts(toks)
        pos = [t for t in cmdparse.strip_redirs(rest[:rest.index("--")] if "--" in rest else rest)
               if not t.startswith("-")]
        if not script or len(pos) < 2 or pos[1] != "FA" or not args or args[0] in ("smoke", "eval", "probe"):
            continue
        env = _submit_env(toks)
        if env.get("SUBEPOCH_OK") == "1":
            continue
        try:
            text = open(_path(script), errors="replace").read()
        except OSError:
            continue
        if not asks_gpu(text) or not re.search(r"^TRAIN=", text, re.M):
            continue
        r = epoch_count(text, args[1] if args[0].startswith("-") else args[0], env)
        if r and r[0] < 1.0:
            out.append("epoch: %s %s trains %d steps x batch %d = %.3g events over a training set of %d events: %.2f "
                       "epochs, under one. Pass --env SUBEPOCH_OK=1 if that is the design." % (
                           script, args[0], r[1], r[2], r[1] * r[2], r[3], r[0]))
    return out


# ------------------------------------------------------------------ wall (2026-11-06)
def wall_need(script_text, arm, env, mode=None, repo=None):
    """tools/short_wall.py's plan for a job_catalog_v3_short.sh job, read the way the script resolves its inputs:
    the arm's case branch (CAT, CROSS, HET, SIGMA_FROM, ITERS_FIXED or K, TRAIN), plus HD4 HD5 under LONG_* and for
    SIGMA_FROM arms, ITERS and width from LONG_FACTOR / LONG_HEADS / GROW_K, V3_AXES in mode eval. None when it cannot
    be read here (training only, smoke or probe, a recipe under $SCRATCH, steps not fixed in the branch)."""
    repo = repo or REPO
    if mode in ("smoke", "probe"):
        return None
    br = _arm_branch(script_text, arm)
    if not br or "TRAIN_ONLY=1" in br:
        return None
    recipe = arm_recipe(script_text, arm)
    if not recipe or "$" in recipe:
        return None
    cat = re.findall(r"\bCAT=(\w+)", br)
    cat = cat[-1] if cat else "v3"
    cross = re.findall(r"\bCROSS=\(([^)]*)\)", br)
    axes = "H1 H2 H2p5 H3 H5 H6 H7E H7c".split() + (cross[-1].split() if cross else [])
    if arm == "dimensionless_twin":
        axes += ["H3p", "H4"]
    het = bool(re.search(r"\bHET=1", br))
    sigma_from = bool(re.search(r"\bSIGMA_FROM=", br))
    iters = None
    m = re.findall(r"\bITERS_FIXED=(\d+)", br)
    if m:
        iters = int(m[-1])
    elif re.search(r"\bWS_PARENT=", br):                    # warm-start arms: ITERS_FIXED=$K, K from the branch
        k = re.findall(r"\bK=(\d+)\b", br)
        kp = re.findall(r"\bK=\$\{ARM#([^}]+)\}", br)
        if k:
            iters = int(k[-1])
        elif kp and arm.startswith(kp[-1]):
            mm = re.match(r"\d+", arm[len(kp[-1]):])
            iters = int(mm.group(0)) if mm else None
    width = None
    if re.search(r"^if \[ -n \"\$LONG_HEADS\$LONG_FACTOR\$LONG_LR\" \]", script_text, re.M) and \
            any(env.get(k) for k in ("LONG_HEADS", "LONG_FACTOR", "LONG_LR")):
        lf = re.search(r"ITERS=\$\(\(\s*(\d+)\s*\*\s*LF\s*\)\)", script_text)
        if not lf:
            return None
        iters = int(lf.group(1)) * int(env.get("LONG_FACTOR") or 1)
        if env.get("GROW_K"):
            iters = int(env["GROW_K"])
        width = int(env.get("LONG_HEADS") or 8)
        axes += ["HD4", "HD5"]
    if sigma_from:
        axes += ["HD4", "HD5"]
    if mode == "eval" and env.get("V3_AXES"):
        axes = env["V3_AXES"].split()
    if iters is None and mode != "eval":
        return None
    sys.path.insert(0, os.path.join(repo, "tools"))
    import short_wall
    return short_wall.plan(recipe, cat, axes, eval_only=(mode == "eval"), iters=iters, sigma_stage=het,
                           eval_stage=sigma_from, width=width)


def wall(segs):
    """A job_catalog_v3_short.sh submission whose --hdr=--time (else the script's own #SBATCH --time) is below the
    job's own wall check (tools/short_wall.py, which the job runs at start and refuses itself on, after queueing and
    start-up) is refused with the value to use. 2026-11-06: catalog_coverage step 61's 12 sign-head jobs at 03:00 against
    03:30 needed; warm_start's growth pair FA-ccin2p3-92d91c6f / 760744cb at 2:20 against 2.38 h."""
    out = []
    for toks in segs or []:
        if not toks or os.path.basename(toks[0]) != "site" or toks[1:2] != ["submit"]:
            continue
        rest = toks[2:]
        if "--check" in rest or "--help" in rest or "-h" in rest:
            continue
        script, args, hdr = _submit_parts(toks)
        if not script or os.path.basename(script) != "job_catalog_v3_short.sh" or not args:
            continue
        try:
            text = open(_path(script), errors="replace").read()
        except OSError:
            continue
        arm = args[1] if args[0].startswith("-") and len(args) > 1 else args[0]
        mode = args[1] if len(args) > 1 and not args[0].startswith("-") else None
        env = _submit_env(toks)
        limit = next((h.split("=", 1)[1] for h in reversed(hdr) if h.startswith("--time=")), None)
        if limit is None:
            lm = re.search(r"^#SBATCH --time=(\S+)", text, re.M)
            limit = lm.group(1) if lm else None
        if not limit:
            continue
        need = wall_need(text, arm, env, mode)
        if not need:
            continue
        sys.path.insert(0, os.path.join(REPO, "tools"))
        import short_wall
        if short_wall.parse_limit(limit) < need["hours"]:
            out.append("wall: %s %s with --hdr=--time=%s is below the %.2f h its own wall check (tools/short_wall.py: %d steps, "
                       "%d probes, width %s) needs and would refuse at start. Use --hdr=--time=%s." % (
                           script, arm, limit, need["hours"], need["iterations"], need["n_probes"],
                           need["rates"]["width"], need["slurm_time"]))
    return out


# ------------------------------------------------------------------ cache (2026-11-07)
CACHE_RM = re.compile(r"\b(rm|rmdir|unlink|rmtree)\b|-delete\b", re.I)


def cache_delete(segs, users=None):
    """A `site run <site> FA -- <cmd>` that deletes under amp_mmap_cache is refused while an active FA job on the site
    names the key (tools/cache_guard.py users); no readable key (a variable, a glob, the root) counts as the whole root."""
    out = []
    for toks in segs or []:
        if not toks or os.path.basename(toks[0]) != "site" or toks[1:2] != ["run"] or "--" not in toks:
            continue
        pos = [t for t in toks[2:toks.index("--")] if not t.startswith("-")]
        if len(pos) < 2:
            continue
        remote = " ".join(toks[toks.index("--") + 1:])
        if "amp_mmap_cache" not in remote or not CACHE_RM.search(remote):
            continue
        keys = re.findall(r"amp_mmap_cache/+([0-9a-f]{8,})", remote) or ["amp_mmap_cache"]
        sys.path.insert(0, os.path.join(REPO, "tools"))
        import cache_guard
        us = (users or cache_guard.users)(pos[0], keys)
        for run, state, key, where in us:
            out.append("cache: `%s` deletes %s on %s while %s (%s) names %s in its %s; wait until it ends, then delete" % (
                remote[:90], ", ".join(keys), pos[0], run, state, key, where))
    return out


# ------------------------------------------------------------------ data deletion by hand (2026-11-11)
DATA_PATH = re.compile(r"amp_data_cache|\bdatasets\b|DATA_DIR|lhe_work|mg5amcnlo|\bruns\b")
DATA_RM = re.compile(r"\b(rm|rmdir|unlink|rmtree|remove|shutil)\b|-delete\b")
PRUNE_TOOLS = re.compile(r"prune_site\.sh|sweep/prune\.py|prune_copies\.py")


def data_delete(segs):
    """`site run <site> FA -- <cmd>` whose remote command deletes under a data path, other than the pruning tools, is refused
    (2026-11-11: a by-hand find -delete in tmp/amp_data_cache removed costly MadEvent probe pools)."""
    out = []
    for toks in segs or []:
        if not toks or os.path.basename(toks[0]) != "site" or toks[1:2] != ["run"] or "--" not in toks:
            continue
        remote = " ".join(toks[toks.index("--") + 1:])
        # our own debris (last component zz_*) is ours to delete; amp_mmap_cache is cache_delete's
        scan = " ".join(w for w in re.split(r"[\s'\"]+", remote) if not os.path.basename(w.rstrip("/")).startswith("zz_"))
        if DATA_PATH.search(scan) and DATA_RM.search(scan) and not PRUNE_TOOLS.search(remote):
            out.append("data: `%s` deletes under a data path on a site by hand; data on a site is deleted only by the project's "
                       "pruning tools (scripts/prune_site.sh, sweep/prune.py, tools/prune_copies.py) (results: under a recorded decision), "
                       "never by hand" % remote[:90])
    return out


SUBMITTING = re.compile(r"\bsite\s+(?:submit|run|launch)\b|(^|[;&|(]|\$\()\s*(sbatch|condor_submit)", re.M)


def expect(segs):
    """--expect KEY=VALUE is compared with the run's RUN_SUMMARY: the JSON form's keys or the plain form's k=v pairs
    (`RUN_SUMMARY lhe_probe gridpool rc=0` gives {"rc": "0"}), so a KEY with blanks never matches and every end of the
    run raises an ALERT (2026-10-31: --expect "lhe_probe gridpool rc=0" on 47 gridpool jobs). Refused here."""
    out = []
    for toks in segs or []:
        if not toks or os.path.basename(toks[0]) != "site" or toks[1:2] != ["submit"]:
            continue
        rest = cmdparse.strip_redirs(toks[2:])
        for k, t in enumerate(rest):
            v = rest[k + 1] if t == "--expect" and k + 1 < len(rest) else (t[9:] if t.startswith("--expect=") else None)
            if v is None:
                continue
            key = v.partition("=")[0]
            if not key or any(c.isspace() for c in key):
                out.append("expect: --expect %r: the key %r is not one RUN_SUMMARY gives (its k=v pairs or JSON keys; "
                           "for `RUN_SUMMARY <name> rc=0` write --expect rc=0)" % (v, key))
    return out


def backtick_in_dq(cmd):
    """an unescaped backtick inside a double-quoted string: bash runs it (2026-12-06, a `plan.py handoff --state "..."` whose
    prose quoted commands in backticks submitted a 221-job batch). Single quotes, quoted heredocs, \\` and $(...) pass.
    shortcut: a plain lexer (no here-string, no ANSI-C quoting), upgrade if a wrong refusal shows."""
    i, n, mode, depth = 0, len(cmd), "", 0   # mode "" plain, '"' inside double quotes; depth: open $( ) levels
    stack = []
    while i < n:
        c = cmd[i]
        if mode == "'":
            mode = stack.pop() if c == "'" else "'"
        elif c == "\\":
            i += 1
        elif mode == '"':
            if c == '"':
                mode = stack.pop()
            elif c == "`":
                return True
            elif cmd.startswith("$(", i):
                stack.append('"'); mode = ""; depth += 1; i += 1
        elif c == "'":
            stack.append(mode); mode = "'"
        elif c == '"':
            stack.append(mode); mode = '"'
        elif cmd.startswith("$(", i):
            depth += 1; stack.append(""); i += 1
        elif c == ")" and depth:
            depth -= 1; mode = stack.pop()
        elif c == "<" and cmd.startswith("<<", i):
            m = re.match(r"<<-?\s*(['\"]?)(\w+)\1", cmd[i:])
            if m:   # skip the body of a heredoc (quoted: nothing runs; unquoted: left to the command's own author)
                end = re.search(r"^\s*%s\s*$" % re.escape(m.group(2)), cmd[i + m.end():], re.M)
                i += m.end() + (end.end() if end else n)
                continue
        i += 1
    return False


def backtick_check(cmd):
    if backtick_in_dq(cmd):
        return ["backtick: an unescaped backtick span sits inside a double-quoted string and bash would run it; "
                "use single quotes or a heredoc (<<'E') for prose, or escape the backtick as \\` inside double quotes"]
    return []


def problems(inp):
    """every check runs on its own: an error in one never switches off another; it refuses a command that submits
    (fails closed) and passes any other."""
    cmd = (inp.get("tool_input") or {}).get("command", "") or ""
    if not cmd:
        return []
    only = set((os.environ.get("SUBMIT_ONLY") or "").split(",")) - {""} if os.environ.get("SUBMIT_TEST") == "1" \
        else set()                                  # tests: one check at a time, to compare it with its old guard
    try:
        scan = cmdparse.scan_text(cmd)
    except Exception:
        scan = cmd
    try:
        segs = cmdparse.commands(cmd)
    except Exception:
        segs = None

    def design_check():
        try:
            subs = submissions(cmd, segs)
        except Exception:
            subs = []                               # not readable as a submission: never refused for its design
        return design(cmd, inp, subs)

    checks = (("placement", lambda: placement(cmd, scan)), ("hpo", lambda: hpo(cmd)), ("plot", lambda: plot(cmd, segs)),
              ("design", design_check), ("budget", lambda: budget(cmd, segs)), ("data", lambda: data(segs)), ("rundir", lambda: rundir(segs)),
              ("expect", lambda: expect(segs)), ("epoch", lambda: epoch(segs)), ("wall", lambda: wall(segs)), ("cache", lambda: cache_delete(segs)),
              ("datadelete", lambda: data_delete(segs)), ("decided", lambda: decided_check(cmd, segs)),
              ("interactive", lambda: interactive_check(cmd, segs)), ("launch", lambda: launch_check(cmd, segs)), ("backtick", lambda: backtick_check(cmd)))
    out = []
    for name, f in checks:
        if only and name not in only:
            continue
        try:
            (NOTES if name in NOTE_CHECKS else out).extend(f())
        except Exception as e:
            if name in ("cache", "datadelete") and CACHE_RM.search(scan):
                out.append("%s: the check failed (%s: %s) on a command that deletes; refused until it can be read"
                           % (name, type(e).__name__, e))
            elif SUBMITTING.search(scan):
                out.append("%s: the check failed (%s: %s) on a command that submits; refused until it can be read"
                           % (name, type(e).__name__, e))
    if not out and (not only or "placement" in only) and RESERVE:
        # registered as `reserve` (with `spend` after the command): the unit is held, spent only once the command ran
        try:
            for site, project in named_submissions(scan):
                if site != "auto" and not site.startswith("-"):
                    v = _reserve(inp, project, site)
                    if v != "ok":       # another agent took the last unit since the dry check
                        out.append("placement: submission to '%s' for '%s' — %s; run `site pick %s` again"
                                   % (site, project, v, project))
        except Exception:
            pass
    elif not out and (not only or "placement" in only):
        # (the old registration, no `reserve`) a unit of the last `site pick` is spent only by a command that goes: one refused by another check (data,
        # budget...) once spent it and left the plan short for the corrected resubmission (2026-10-30)
        try:
            for site, project in named_submissions(scan):
                if site != "auto" and not site.startswith("-"):
                    if spend_unit(project, site) == "ok":
                        _log_spent(inp, project, site)
        except Exception:
            pass
    return out


NOTE_CHECKS = {"hpo"}       # judgments about content: their lines go to NOTES (additionalContext), never to a refusal
NOTES = []
RESERVE = False             # set by `submit_guard.py reserve` (PreToolUse); the flag sits in the hook command, so a
RESERVE_TTL = 900           # session's hook snapshot always pairs reserve with spend; a reservation no PostToolUse
                            # confirms (a parallel PreToolUse hook refused the command) lapses after 15 min


def _reserved_file():
    return os.path.join(os.path.expanduser("~/.local/share/ccorch/placement"), "reserved.json")


def _reservations():
    try:
        d = json.load(open(_reserved_file()))
    except Exception:
        return []
    return [x for x in d if time.time() - x.get("ts", 0) < RESERVE_TTL]


def _held(project, site):
    return sum(1 for x in _reservations() if x["project"] == project and x["site"] == site)


def _use_key(inp):
    """the tool call's own id (the same in PreToolUse and PostToolUse), else the command's hash"""
    return inp.get("tool_use_id") or _cmd_key(inp)


def _reserve(inp, project, site):
    """hold one unit for this call: checked and written under the lock, so two calls never take the last unit."""
    with _placement_lock():
        v = _spend_unit(project, site, dry=True)
        if v != "ok":
            return v
        d = _reservations() + [{"key": _use_key(inp), "project": project, "site": site, "ts": time.time()}]
        f = _reserved_file()
        json.dump(d, open(f + ".tmp", "w"))
        os.replace(f + ".tmp", f)
        return "ok"


def spend(inp):
    """PostToolUse and PostToolUseFailure (registered with `reserve`): the units this call reserved are spent, or just
    released when a failure submitted nothing (one `site` step refused with a `site:` line, as refund reads it)."""
    gone = not (inp.get("hook_event_name") == "PostToolUseFailure" and _nothing_submitted(inp))
    with _placement_lock():
        key, d = _use_key(inp), _reservations()
        mine = [x for x in d if x["key"] == key]
        if not mine:
            return 0
        f = _reserved_file()
        json.dump([x for x in d if x["key"] != key], open(f + ".tmp", "w"))
        os.replace(f + ".tmp", f)
        for x in mine if gone else []:
            _spend_unit(x["project"], x["site"])
    return 0


def _spent_file():
    return os.path.join(os.path.expanduser("~/.local/share/ccorch/placement"), "spent_pending.json")


def _cmd_key(inp):
    return hashlib.sha1(((inp.get("tool_input") or {}).get("command", "") or "").encode()).hexdigest()


@_locked
def _log_spent(inp, project, site):
    """the unit just spent, kept so the failure hook can return it if `site submit` itself refuses the command."""
    f = _spent_file()
    try:
        d = json.load(open(f))
    except Exception:
        d = []
    d = [x for x in d if time.time() - x["ts"] < 3600]
    d.append({"key": _cmd_key(inp), "project": project, "site": site, "ts": time.time()})
    json.dump(d, open(f, "w"))


def _nothing_submitted(inp):
    """a failed command submitted nothing: one `site` step refused with a `site:` line (or `site sync && site submit`)."""
    cmd = (inp.get("tool_input") or {}).get("command", "") or ""
    # only a command that is one `site` step in all (one submission, nothing chained): in a chain the failing `site:`
    # line may belong to another step while an earlier submission went through, and its unit must stay spent
    steps = list(re.finditer(r"(?:^|[;&|(]|\$\()\s*site\s+(\S+)", cmd, re.M))
    if len(named_submissions(cmd)) != 1 or not steps:
        return False
    # one `site` step, or `site sync ... && site submit ...`: a `&&` chain whose last step is the submission stops at
    # the first refusal, so the submission never ran (2026-11-26: sync refused over uncommitted changes kept the slot)
    if len(steps) > 1 and not (steps[-1].group(1) == "submit" and not re.search(r"[;|\n]|\|\|", cmd.strip())):
        return False
    msg = "%s %s" % (inp.get("error", ""), json.dumps(inp.get("tool_response", "")))
    if not re.search(r"(^|\\n|\s|[\"'])site: ", msg):
        return False
    # a submission that registered a run (`run FA-<site>-<id>`) went through, whatever else the output says
    return not re.search(r"\bFA-[a-z0-9]+-[0-9a-f]{8}\b", msg)


@_locked
def refund(inp):
    """PostToolUseFailure only (a piped `site submit | tail` masks the exit status, so it is refused up front rather than
    refunded; the PostToolUse registration was dropped in dcbcb1650): a command that failed with a `site:` refusal (dirty working copy, ...) submitted nothing, so
    the units it spent in problems() go back to the plan (2026-10-31: a refused `site submit` cost a `site pick` slot)."""
    if not _nothing_submitted(inp):
        return 0
    f = _spent_file()
    try:
        d = json.load(open(f))
    except Exception:
        return 0
    key, keep = _cmd_key(inp), []
    for x in d:
        if x["key"] != key:
            keep.append(x)
            continue
        pf = os.path.join(os.path.dirname(f), "%s.json" % x["project"])
        try:
            pl = json.load(open(pf))
            pl["quota"][x["site"]] = int(pl["quota"].get(x["site"], 0)) + 1
            json.dump(pl, open(pf, "w"))
        except Exception:
            pass
    json.dump(keep, open(f, "w"))
    return 0


def main():
    try:
        inp = json.loads(sys.stdin.read() or "{}")
    except ValueError:
        return 0
    if "refund" in sys.argv[1:]:
        return refund(inp)
    if "spend" in sys.argv[1:]:
        return spend(inp)
    global RESERVE
    RESERVE = "reserve" in sys.argv[1:]
    bad = problems(inp)
    if bad:
        sys.stderr.write("BLOCKED by submit_guard:\n" + "\n".join("  " + b for b in bad) + "\n")
        return 2
    if NOTES:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext":
                          "submit_guard notes (not refusals):\n  " + "\n  ".join(NOTES)}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
